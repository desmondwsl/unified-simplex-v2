import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_ops import simplex_scan, simplex_hop


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d, mult):
        super().__init__()
        h = max(8, int(d * mult) // 8 * 8)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


def apply_rope(q, k):
    N, dh = q.shape[2], q.shape[3]
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=q.device).float() / dh))
    freqs = torch.outer(torch.arange(N, device=q.device).float(), inv_freq)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def rot(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    return rot(q), rot(k)


class RoPEAttention(nn.Module):
    def __init__(self, d_model=768, n_heads=12):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, pgd_steps=None):
        B, N, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(B, N, d)), x.new_zeros(())


class UnifiedSimplexV2Turbo(nn.Module):
    """0%-Attention, O(1)-memory sequence mixer with fused Triton inter-chunk scan
    and SRAM-resident intra-chunk multi-hop PGD propagation."""

    def __init__(self, d_model=768, n_heads=12, C=64, k_conv=4):
        super().__init__()
        self.n_heads = n_heads
        self.K = d_model // n_heads
        self.C = C
        r = d_model // 4

        self.local_conv = nn.Conv1d(
            d_model, d_model, kernel_size=k_conv, padding=k_conv - 1, groups=d_model
        )
        self.W_src = nn.Linear(d_model, d_model, bias=False)
        self.W_dst = nn.Sequential(
            nn.Linear(d_model, r, bias=False), nn.Linear(r, d_model, bias=False)
        )
        self.W_qry = nn.Sequential(
            nn.Linear(d_model, r, bias=False), nn.Linear(r, d_model, bias=False)
        )
        self.concept_enc = nn.Linear(d_model, d_model, bias=False)
        self.temp_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.4))

        # Fused projection: [u_raw (d), ogate_raw (d), dec_raw (H), beta_raw (H)]
        self.W_fused = nn.Linear(d_model, 2 * d_model + 2 * n_heads, bias=True)
        nn.init.zeros_(self.W_fused.bias)
        with torch.no_grad():
            self.W_fused.bias[2 * d_model : 2 * d_model + n_heads].fill_(-3.0)

        self.eta_logit = nn.Parameter(torch.full((1, n_heads, 1, 1, 1), 1.4))
        self.alpha_logit = nn.Parameter(torch.full((1, n_heads, 1, 1, 1), -1.2))
        self.concept_dict = nn.Parameter(
            torch.randn(n_heads, self.K, self.K) * (self.K ** -0.5)
        )
        self.out_norm = RMSNorm(d_model)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, pgd_steps=1):
        B, N, d = x.shape
        H, K, C = self.n_heads, self.K, self.C
        n_chunks = N // C

        conv_out = F.silu(self.local_conv(x.transpose(1, 2))[:, :, :N].transpose(1, 2))
        x_in = x + conv_out

        # Use autocast linear output dtype (BF16/FP16), not FP32 embedding dtype
        fused = self.W_fused(x_in)
        dtype = fused.dtype
        u_raw, ogate_raw, dec_raw, beta_raw = fused.split([d, d, H, H], dim=-1)
        u = u_raw.view(B, N, H, K).transpose(1, 2)

        # Batched shared-simplex concept projections for [key, value, query]
        h_all = torch.cat(
            [self.W_src(conv_out), x + self.W_dst(conv_out), x + self.W_qry(conv_out)],
            dim=0,
        )
        temp = F.softplus(self.temp_raw).float() + 0.15
        logits_all = self.concept_enc(h_all).view(3 * B, N, H, K).transpose(1, 2)
        probs_all = F.softmax(logits_all.float() / temp, dim=-1).to(dtype)
        k, v, z0 = probs_all.chunk(3, dim=0)

        # Per-concept selective overwrite + base decay
        beta = 0.9 * torch.sigmoid(beta_raw).transpose(1, 2).unsqueeze(-1)
        log_r_base = -F.softplus(dec_raw).transpose(1, 2).unsqueeze(-1)
        k_w = k * beta
        log_r_vec = (
            log_r_base.float() + torch.log1p(-k_w.float().clamp(max=0.95))
        ).clamp(min=-2.0)

        k_w_f = k_w.view(B, H, n_chunks, C, K).float()
        v_c = v.view(B, H, n_chunks, C, K)
        u_c = u.view(B, H, n_chunks, C, K)
        z0_c = z0.view(B, H, n_chunks, C, K)

        # Midpoint-stabilized intra-chunk cumulative decay
        gamma_d = torch.cumsum(log_r_vec.view(B, H, n_chunks, C, K), dim=-2)
        gamma_mid = gamma_d[..., C // 2 : C // 2 + 1, :]
        exp_pos = torch.exp((gamma_d - gamma_mid).clamp(-15.0, 15.0))
        exp_neg = torch.exp((gamma_mid - gamma_d).clamp(-15.0, 15.0))
        d_in = torch.exp(gamma_d)
        d_out = torch.exp(gamma_d[..., -1:, :] - gamma_d)
        chunk_decay = torch.exp(gamma_d[..., -1, :])

        k_out = (k_w_f * d_out).to(dtype)
        kvu_chunks = k_out.transpose(-2, -1) @ torch.cat([v_c, u_c], dim=-1)
        m_chunks = k_out.float().sum(dim=-2)

        # Kernel A: Fused Triton Inter-Chunk Scan
        SU_prev, m_prev = simplex_scan(kvu_chunks, m_chunks, chunk_decay)
        S_prev, U_prev = SU_prev.split(K, dim=-1)

        k_scaled_f = k_w_f * exp_neg
        m_t = m_prev.unsqueeze(-2) * d_in + exp_pos * torch.cumsum(k_scaled_f, dim=-2)
        inv_m = torch.reciprocal(m_t + 1e-3)

        d_in_bf = d_in.to(dtype)
        exp_pos_bf = exp_pos.to(dtype)
        k_scaled_bf = k_scaled_f.to(dtype)

        eta = torch.sigmoid(self.eta_logit).to(dtype)
        alpha = torch.sigmoid(self.alpha_logit).to(dtype)
        z = z0_c

        # Kernel B: Fused SRAM-Resident Multi-Hop Contraction Loop
        for _ in range(pgd_steps):
            z_norm = (z.float() * inv_m).to(dtype)
            hop = simplex_hop(
                z_norm * d_in_bf, z_norm * exp_pos_bf, k_scaled_bf, S_prev, v_c
            )
            p_hop = hop + (1.0 - hop.sum(dim=-1, keepdim=True)).clamp(min=0.0) * z
            z = (1.0 - eta) * z + eta * (alpha * z0_c + (1.0 - alpha) * p_hop)

        # Signed register readout (reuses Kernel B)
        z_norm = (z.float() * inv_m).to(dtype)
        dyn_out = simplex_hop(
            z_norm * d_in_bf, z_norm * exp_pos_bf, k_scaled_bf, U_prev, u_c
        ).reshape(B, H, N, K)

        z_flat = z.reshape(B, H, N, K)
        z_bar = z_flat.float().mean(dim=(0, 2))
        lb_loss = (K * (z_bar ** 2).sum(dim=-1) - 1.0).mean()

        static_out = torch.einsum("bhnk,hkd->bhnd", z_flat, self.concept_dict.to(dtype))
        combined = (static_out + dyn_out).transpose(1, 2).contiguous().view(B, N, d)
        return self.out(F.silu(ogate_raw) * self.out_norm(combined)), lb_loss


class Block(nn.Module):
    def __init__(self, d_model, mixer, ffn_mult):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = mixer
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mult=ffn_mult)

    def forward(self, x, pgd_steps=1):
        m_out, lb = self.mixer(self.norm1(x), pgd_steps=pgd_steps)
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x, lb
