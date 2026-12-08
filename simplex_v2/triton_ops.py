import torch
import triton
import triton.language as tl


# ============================================================
# KERNEL A: Fused Inter-Chunk (S, U, m) Scan (Fwd + Bwd)
# ============================================================
@triton.jit
def _simplex_scan_fwd_kernel(
    KV_ptr, MC_ptr, CD_ptr, SU_prev_ptr, M_prev_ptr,
    n_chunks, K, D_col,
    s_su_bh, s_su_c, s_su_i, s_su_j, s_m_bh, s_m_c, s_m_i,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr,
):
    bh, pid_i = tl.program_id(0), tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = tl.arange(0, BLOCK_J)
    mask_i = offs_i < K
    mask_ij = mask_i[:, None] & (offs_j[None, :] < D_col)

    su_state = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
    m_state = tl.zeros((BLOCK_I,), dtype=tl.float32)
    su_base = bh * s_su_bh + offs_i[:, None] * s_su_i + offs_j[None, :] * s_su_j
    m_base = bh * s_m_bh + offs_i * s_m_i

    for c in range(n_chunks):
        su_off, m_off = su_base + c * s_su_c, m_base + c * s_m_c
        tl.store(SU_prev_ptr + su_off, su_state, mask=mask_ij)
        tl.store(M_prev_ptr + m_off, m_state, mask=mask_i)
        cd = tl.load(CD_ptr + m_off, mask=mask_i, other=0.0).to(tl.float32)
        kv = tl.load(KV_ptr + su_off, mask=mask_ij, other=0.0).to(tl.float32)
        mc = tl.load(MC_ptr + m_off, mask=mask_i, other=0.0).to(tl.float32)
        su_state = cd[:, None] * su_state + kv
        m_state = cd * m_state + mc


@triton.jit
def _simplex_scan_bwd_kernel(
    dSU_prev_ptr, dM_prev_ptr, SU_prev_ptr, M_prev_ptr, CD_ptr,
    dKV_ptr, dMC_ptr, dCD_ptr,
    n_chunks, K, D_col,
    s_su_bh, s_su_c, s_su_i, s_su_j, s_m_bh, s_m_c, s_m_i,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr,
):
    bh, pid_i = tl.program_id(0), tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = tl.arange(0, BLOCK_J)
    mask_i = offs_i < K
    mask_ij = mask_i[:, None] & (offs_j[None, :] < D_col)

    g_su = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
    g_m = tl.zeros((BLOCK_I,), dtype=tl.float32)
    su_base = bh * s_su_bh + offs_i[:, None] * s_su_i + offs_j[None, :] * s_su_j
    m_base = bh * s_m_bh + offs_i * s_m_i

    for rev_c in range(n_chunks):
        c = n_chunks - 1 - rev_c
        su_off, m_off = su_base + c * s_su_c, m_base + c * s_m_c
        tl.store(dKV_ptr + su_off, g_su, mask=mask_ij)
        tl.store(dMC_ptr + m_off, g_m, mask=mask_i)
        su_prev = tl.load(SU_prev_ptr + su_off, mask=mask_ij, other=0.0).to(tl.float32)
        m_prev = tl.load(M_prev_ptr + m_off, mask=mask_i, other=0.0).to(tl.float32)
        tl.store(dCD_ptr + m_off, tl.sum(g_su * su_prev, axis=1) + g_m * m_prev, mask=mask_i)
        cd = tl.load(CD_ptr + m_off, mask=mask_i, other=0.0).to(tl.float32)
        dy_su = tl.load(dSU_prev_ptr + su_off, mask=mask_ij, other=0.0).to(tl.float32)
        dy_m = tl.load(dM_prev_ptr + m_off, mask=mask_i, other=0.0).to(tl.float32)
        g_su = g_su * cd[:, None] + dy_su
        g_m = g_m * cd + dy_m


@torch.library.custom_op("simplex::scan_fwd", mutates_args=())
def simplex_scan(
    kv_chunks: torch.Tensor,
    m_chunks: torch.Tensor,
    chunk_decay: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    kv_c = kv_chunks.contiguous()
    m_c = m_chunks.contiguous().float()
    cd_c = chunk_decay.contiguous().float()
    B, H, n_chunks, K, D_col = kv_c.shape

    su_prev = torch.empty(kv_c.shape, dtype=kv_c.dtype, device=kv_c.device)
    m_prev = torch.empty(m_c.shape, dtype=torch.float32, device=m_c.device)

    BLOCK_I, BLOCK_J = 8, triton.next_power_of_2(D_col)
    grid = (B * H, triton.cdiv(K, BLOCK_I))
    _simplex_scan_fwd_kernel[grid](
        kv_c, m_c, cd_c, su_prev, m_prev,
        n_chunks, K, D_col,
        kv_c.stride(1), kv_c.stride(2), kv_c.stride(3), kv_c.stride(4),
        m_c.stride(1), m_c.stride(2), m_c.stride(3),
        BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
    )
    return su_prev, m_prev


@simplex_scan.register_fake
def _(kv_chunks, m_chunks, chunk_decay):
    return (
        torch.empty(kv_chunks.shape, dtype=kv_chunks.dtype, device=kv_chunks.device),
        torch.empty(m_chunks.shape, dtype=torch.float32, device=m_chunks.device),
    )


@torch.library.custom_op("simplex::scan_bwd", mutates_args=())
def _scan_bwd_op(
    d_su_prev: torch.Tensor,
    d_m_prev: torch.Tensor,
    su_prev: torch.Tensor,
    m_prev: torch.Tensor,
    cd_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, n_chunks, K, D_col = su_prev.shape
    d_su_c = d_su_prev.contiguous()
    d_m_c = d_m_prev.contiguous().float()

    d_kv = torch.empty(su_prev.shape, dtype=su_prev.dtype, device=su_prev.device)
    d_mc = torch.empty(m_prev.shape, dtype=m_prev.dtype, device=m_prev.device)
    d_cd = torch.empty(cd_c.shape, dtype=cd_c.dtype, device=cd_c.device)

    BLOCK_I, BLOCK_J = 8, triton.next_power_of_2(D_col)
    grid = (B * H, triton.cdiv(K, BLOCK_I))
    _simplex_scan_bwd_kernel[grid](
        d_su_c, d_m_c, su_prev, m_prev, cd_c,
        d_kv, d_mc, d_cd,
        n_chunks, K, D_col,
        su_prev.stride(1), su_prev.stride(2), su_prev.stride(3), su_prev.stride(4),
        m_prev.stride(1), m_prev.stride(2), m_prev.stride(3),
        BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
    )
    return d_kv, d_mc, d_cd


@_scan_bwd_op.register_fake
def _(d_su_prev, d_m_prev, su_prev, m_prev, cd_c):
    return (
        torch.empty(su_prev.shape, dtype=su_prev.dtype, device=su_prev.device),
        torch.empty(m_prev.shape, dtype=m_prev.dtype, device=m_prev.device),
        torch.empty(cd_c.shape, dtype=cd_c.dtype, device=cd_c.device),
    )


simplex_scan.register_autograd(
    lambda ctx, d_su_prev, d_m_prev: _scan_bwd_op(d_su_prev, d_m_prev, *ctx.saved_tensors),
    setup_context=lambda ctx, inputs, output: ctx.save_for_backward(
        output[0], output[1], inputs[2].contiguous().float()
    ),
)


# ============================================================
# KERNEL B: Fused Intra-Chunk SRAM Hop (Zero HBM for C x C)
#   Computes Y = Q1 @ S + tril(Q2 @ Ks^T) @ V entirely in SRAM
# ============================================================
@triton.jit
def _simplex_hop_fwd_kernel(
    Q1_ptr, Q2_ptr, KS_ptr, S_ptr, V_ptr, Y_ptr,
    s_m, s_r, s_c, s_sm, s_sr, s_sc,
    C: tl.constexpr, K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, C)
    offs_k = tl.arange(0, K)

    base_ck = pid * s_m + offs_c[:, None] * s_r + offs_k[None, :] * s_c
    base_kk = pid * s_sm + offs_k[:, None] * s_sr + offs_k[None, :] * s_sc

    q2 = tl.load(Q2_ptr + base_ck)
    ks = tl.load(KS_ptr + base_ck)
    A = tl.dot(q2, tl.trans(ks))
    causal = offs_c[:, None] >= offs_c[None, :]
    A = tl.where(causal, A, 0.0).to(q2.dtype)
    v = tl.load(V_ptr + base_ck)
    acc = tl.dot(A, v)

    q1 = tl.load(Q1_ptr + base_ck)
    s = tl.load(S_ptr + base_kk)
    acc += tl.dot(q1, s)

    tl.store(Y_ptr + base_ck, acc.to(q1.dtype))


@triton.jit
def _simplex_hop_bwd_kernel(
    dY_ptr, Q1_ptr, Q2_ptr, KS_ptr, S_ptr, V_ptr,
    dQ1_ptr, dQ2_ptr, dKS_ptr, dS_ptr, dV_ptr,
    s_m, s_r, s_c, s_sm, s_sr, s_sc,
    C: tl.constexpr, K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, C)
    offs_k = tl.arange(0, K)

    base_ck = pid * s_m + offs_c[:, None] * s_r + offs_k[None, :] * s_c
    base_kk = pid * s_sm + offs_k[:, None] * s_sr + offs_k[None, :] * s_sc
    causal = offs_c[:, None] >= offs_c[None, :]

    dy = tl.load(dY_ptr + base_ck)
    dt = dy.dtype

    s = tl.load(S_ptr + base_kk)
    tl.store(dQ1_ptr + base_ck, tl.dot(dy, tl.trans(s)).to(dt))

    q1 = tl.load(Q1_ptr + base_ck)
    tl.store(dS_ptr + base_kk, tl.dot(tl.trans(q1), dy).to(dt))

    q2 = tl.load(Q2_ptr + base_ck)
    ks = tl.load(KS_ptr + base_ck)
    A = tl.where(causal, tl.dot(q2, tl.trans(ks)), 0.0).to(dt)
    tl.store(dV_ptr + base_ck, tl.dot(tl.trans(A), dy).to(dt))

    v = tl.load(V_ptr + base_ck)
    dA = tl.where(causal, tl.dot(dy, tl.trans(v)), 0.0).to(dt)
    tl.store(dQ2_ptr + base_ck, tl.dot(dA, ks).to(dt))
    tl.store(dKS_ptr + base_ck, tl.dot(tl.trans(dA), q2).to(dt))


@torch.library.custom_op("simplex::hop_fwd", mutates_args=())
def simplex_hop(
    q1: torch.Tensor,
    q2: torch.Tensor,
    ks: torch.Tensor,
    s: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    dt = s.dtype
    shape = q1.shape
    C, K = shape[-2], shape[-1]
    M = q1.numel() // (C * K)

    q1_f = q1.to(dt).contiguous().view(M, C, K)
    q2_f = q2.to(dt).contiguous().view(M, C, K)
    ks_f = ks.to(dt).contiguous().view(M, C, K)
    s_f = s.contiguous().view(M, K, K)
    v_f = v.to(dt).contiguous().view(M, C, K)
    y_f = torch.empty_like(q1_f)

    _simplex_hop_fwd_kernel[(M,)](
        q1_f, q2_f, ks_f, s_f, v_f, y_f,
        q1_f.stride(0), q1_f.stride(1), q1_f.stride(2),
        s_f.stride(0), s_f.stride(1), s_f.stride(2),
        C=C, K=K, num_warps=4,
    )
    return y_f.view(shape)


@simplex_hop.register_fake
def _(q1, q2, ks, s, v):
    return torch.empty(q1.shape, dtype=s.dtype, device=q1.device)


@torch.library.custom_op("simplex::hop_bwd", mutates_args=())
def _hop_bwd_op(
    dy: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
    ks: torch.Tensor,
    s: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = s.dtype
    shape, s_shape = q1.shape, s.shape
    C, K = shape[-2], shape[-1]
    M = q1.numel() // (C * K)

    dy_f = dy.to(dt).contiguous().view(M, C, K)
    q1_f = q1.to(dt).contiguous().view(M, C, K)
    q2_f = q2.to(dt).contiguous().view(M, C, K)
    ks_f = ks.to(dt).contiguous().view(M, C, K)
    s_f = s.contiguous().view(M, K, K)
    v_f = v.to(dt).contiguous().view(M, C, K)

    dq1 = torch.empty_like(q1_f)
    dq2 = torch.empty_like(q2_f)
    dks = torch.empty_like(ks_f)
    ds = torch.empty_like(s_f)
    dv = torch.empty_like(v_f)

    _simplex_hop_bwd_kernel[(M,)](
        dy_f, q1_f, q2_f, ks_f, s_f, v_f,
        dq1, dq2, dks, ds, dv,
        q1_f.stride(0), q1_f.stride(1), q1_f.stride(2),
        s_f.stride(0), s_f.stride(1), s_f.stride(2),
        C=C, K=K, num_warps=4,
    )
    return (
        dq1.to(q1.dtype).view(shape),
        dq2.to(q2.dtype).view(shape),
        dks.to(ks.dtype).view(shape),
        ds.view(s_shape),
        dv.to(v.dtype).view(shape),
    )


@_hop_bwd_op.register_fake
def _(dy, q1, q2, ks, s, v):
    return (
        torch.empty(q1.shape, dtype=q1.dtype, device=q1.device),
        torch.empty(q2.shape, dtype=q2.dtype, device=q2.device),
        torch.empty(ks.shape, dtype=ks.dtype, device=ks.device),
        torch.empty(s.shape, dtype=s.dtype, device=s.device),
        torch.empty(v.shape, dtype=v.dtype, device=v.device),
    )


simplex_hop.register_autograd(
    lambda ctx, dy: _hop_bwd_op(dy, *ctx.saved_tensors),
    setup_context=lambda ctx, inputs, output: ctx.save_for_backward(*inputs),
)
