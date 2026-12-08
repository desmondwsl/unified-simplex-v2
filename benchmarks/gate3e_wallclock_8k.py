import os
import sys
import math
import time
import random
import torch
import torch.nn.functional as F
import tiktoken
from datasets import load_dataset

# Ensure project root is on sys.path when running directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simplex_v2.model import SimplexLM

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

WALL_CLOCK_SEC = 600  # 10 min per model (~20 min total on NVIDIA L4)


def load_fineweb_edu(
    cache_path="fineweb_edu_68m.pt",
    train_tokens=66_000_000,
    val_tokens=2_000_000,
):
    if os.path.exists(cache_path):
        print(f"Loading cached tokens from {cache_path}...")
        data = torch.load(cache_path, weights_only=True)
        return data["train"], data["val"]

    print("Streaming & tokenizing FineWeb-Edu (~68M BPE tokens)...")
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    )
    buf, target = [], train_tokens + val_tokens
    for row in ds:
        buf.extend(enc.encode_ordinary(row["text"]))
        buf.append(enc.eot_token)
        if len(buf) >= target:
            break
    all_toks = torch.tensor(buf[:target], dtype=torch.int32)
    train_data, val_data = all_toks[:train_tokens], all_toks[train_tokens:]
    torch.save({"train": train_data, "val": val_data}, cache_path)
    return train_data, val_data


def make_fixed_val_batches(val_data, N, device, n_batches=16):
    stride = max((len(val_data) - N - 1) // n_batches, 1)
    batches = []
    for idx in range(n_batches):
        pos = (idx * stride) % (len(val_data) - N - 1)
        x = val_data[pos : pos + N].unsqueeze(0).to(device, dtype=torch.long)
        y = val_data[pos + 1 : pos + N + 1].unsqueeze(0).to(device, dtype=torch.long)
        batches.append((x, y))
    return batches


@torch.no_grad()
def eval_ppl(model, val_batches, dtype, pgd_steps=1):
    model.eval()
    losses = []
    for x, y in val_batches:
        with torch.amp.autocast("cuda", dtype=dtype):
            logits, _ = model(x, pgd_steps=pgd_steps)
            losses.append(
                F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
            )
    return math.exp(sum(losses) / len(losses))


def wsd_lr_mult(frac):
    if frac < 0.05:
        return max(0.05, frac / 0.05)
    elif frac < 0.80:
        return 1.0
    return max(0.05, (1.0 - frac) / 0.20)


def train_wall_clock(
    arch,
    train_data,
    val_8k,
    val_16k,
    device,
    wall_clock_sec=600,
    micro_B=1,
    accum=2,
    N=8192,
):
    torch.manual_seed(42)
    random.seed(42)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raw_model = SimplexLM(arch=arch).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    model = torch.compile(raw_model)

    base_lr = 6e-4
    opt = torch.optim.AdamW(
        model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    eff_B = micro_B * accum

    # Compile warmup (excluded from equal-time timer for both models)
    print(f"\n--- Compiling & Warming Up {arch} ({n_params:,} params) at N={N} ---")
    model.train()
    for t_w in ([1] if arch == "transformer_rope" else [1, 2]):
        x_w = torch.randint(0, 50304, (micro_B, N), device=device)
        y_w = torch.randint(0, 50304, (micro_B, N), device=device)
        with torch.amp.autocast("cuda", dtype=dtype):
            logits, lb = model(x_w, pgd_steps=t_w)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_w.view(-1)) + 0.01 * lb
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    init_ppl = eval_ppl(raw_model, val_8k, dtype, pgd_steps=1)
    print(
        f"--- Wall-Clock Crossover (N={N}): {arch} | Budget = {wall_clock_sec}s "
        f"| Step-0 PPL = {init_ppl:.1f} ---"
    )
    checkpoints = [0.25, 0.50, 0.75, 1.00]
    next_cp = 0
    curve = {}
    step = 0
    train_elapsed = 0.0

    while True:
        frac = min(1.0, train_elapsed / wall_clock_sec)
        for pg in opt.param_groups:
            pg["lr"] = base_lr * wsd_lr_mult(frac)

        model.train()
        opt.zero_grad(set_to_none=True)
        t_step = time.perf_counter()
        for _ in range(accum):
            ix = torch.randint(0, len(train_data) - N - 1, (micro_B,))
            x = torch.stack([train_data[i : i + N] for i in ix]).to(
                device, dtype=torch.long
            )
            y = torch.stack([train_data[i + 1 : i + N + 1] for i in ix]).to(
                device, dtype=torch.long
            )
            t_steps = 1 if arch == "transformer_rope" else (1 if step % 4 != 0 else 2)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits, lb = model(x, pgd_steps=t_steps)
                loss = (
                    F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                    + 0.01 * lb
                ) / accum
            scaler.scale(loss).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        train_elapsed += time.perf_counter() - t_step
        step += 1

        if next_cp < len(checkpoints) and train_elapsed >= checkpoints[next_cp] * wall_clock_sec:
            pct = int(checkpoints[next_cp] * 100)
            vp = eval_ppl(raw_model, val_8k, dtype, pgd_steps=1)
            tok_s = (step * eff_B * N) / train_elapsed
            curve[pct] = (vp, step, (step * eff_B * N) / 1e6, tok_s)
            print(
                f"  [{pct:3d}% | {train_elapsed:5.1f}s] step={step:4d} "
                f"({(step * eff_B * N) / 1e6:5.1f}M tok) | val_PPL_8192={vp:.2f} | {tok_s:,.0f} tok/s"
            )
            next_cp += 1
            if next_cp >= len(checkpoints):
                break

    p8k = curve[100][0]
    p16k = eval_ppl(raw_model, val_16k, dtype, pgd_steps=1)
    torch.save(raw_model.state_dict(), f"gate3e_{arch}_124m.pt")
    return {
        "params": n_params,
        "curve": curve,
        "p8k": p8k,
        "p16k": p16k,
        "steps": step,
        "tok_m": (step * eff_B * N) / 1e6,
        "tok_s": (step * eff_B * N) / train_elapsed,
        "model": raw_model,
        "dtype": dtype,
    }


def main():
    device = "cuda"
    train_data, val_data = load_fineweb_edu()
    val_8k = make_fixed_val_batches(val_data, 8192, device, n_batches=16)
    val_16k = make_fixed_val_batches(val_data, 16384, device, n_batches=8)

    res = {}
    for arch in ("transformer_rope", "unified_simplex_v2"):
        res[arch] = train_wall_clock(
            arch, train_data, val_8k, val_16k, device, wall_clock_sec=WALL_CLOCK_SEC
        )
        torch.cuda.empty_cache()

    print(
        f"\n================ GATE 3E: COMPUTE-MATCHED 124M @ N=8192 "
        f"({WALL_CLOCK_SEC}s EQUAL GPU TIME) ================"
    )
    print(
        f"{'Model (124M)':<22} | {'Attn':>4} | {'Tok/s':>8} | {'Tokens':>7} "
        f"| {'ID PPL 8192':>11} | {'OOD PPL 16384':>13}"
    )
    print("-" * 82)
    for arch, attn in (("transformer_rope", "100%"), ("unified_simplex_v2", "0%")):
        r = res[arch]
        print(
            f"{arch:<22} | {attn:>4} | {r['tok_s']:>8,.0f} | {r['tok_m']:>6.1f}M "
            f"| {r['p8k']:>11.2f} | {r['p16k']:>13.2f}"
        )

    print("\n================ WALL-CLOCK CURVE (VAL PPL 8192 AT EQUAL GPU TIME) ================")
    print(f"{'Time %':<8} | {'RoPE PPL (Tok)':>18} | {'SimplexV2 PPL (Tok)':>22} | {'Delta (V2 - RoPE)':>18}")
    print("-" * 74)
    for pct in (25, 50, 75, 100):
        a, _, ta, _ = res["transformer_rope"]["curve"][pct]
        b, _, tb, _ = res["unified_simplex_v2"]["curve"][pct]
        print(f"{pct:>3d}%     | {a:>8.2f} ({ta:>5.1f}M) | {b:>11.2f} ({tb:>5.1f}M) | {b - a:>+18.2f}")

    print("\n================ 124M TEST-TIME PGD SCALING @ N=8192/16384 ================")
    print(f"{'PGD Steps (T)':<14} | {'ID PPL 8192':>12} | {'OOD PPL 16384':>14}")
    print("-" * 48)
    m_v2, dt = res["unified_simplex_v2"]["model"], res["unified_simplex_v2"]["dtype"]
    for T in (0, 1, 2, 4, 8):
        print(
            f"T = {T:<10d} | {eval_ppl(m_v2, val_8k, dt, T):>12.2f} "
            f"| {eval_ppl(m_v2, val_16k, dt, T):>14.2f}"
        )


if __name__ == "__main__":
    main()
