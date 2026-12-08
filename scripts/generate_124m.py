import os
import sys
import time
import torch
import torch.nn.functional as F
import tiktoken

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simplex_v2.model import SimplexLM


@torch.no_grad()
def generate(
    model,
    enc,
    prompt,
    device,
    dtype,
    max_new_tokens=64,
    pgd_steps=1,
    temp=0.8,
    top_k=40,
    rep_pen=1.15,
    seed=42,
):
    torch.manual_seed(seed)
    ids = enc.encode_ordinary(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        L = idx.shape[1]
        # Right-pad to multiple of C=64 (strictly causal -> zero effect on logit at L-1)
        pad = (64 - (L % 64)) % 64
        x_in = F.pad(idx, (0, pad), value=0) if pad > 0 else idx

        with torch.amp.autocast("cuda", dtype=dtype):
            logits, _ = model(x_in, pgd_steps=pgd_steps)
        next_logits = logits[0, L - 1, :].float()

        for tok in set(idx[0].tolist()):
            next_logits[tok] = (
                next_logits[tok] / rep_pen
                if next_logits[tok] > 0
                else next_logits[tok] * rep_pen
            )

        next_logits = next_logits / temp
        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[-1]] = -float("inf")

        probs = F.softmax(next_logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_tok.unsqueeze(0)], dim=1)

    return enc.decode(idx[0].tolist())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    enc = tiktoken.get_encoding("gpt2")

    rope_ckpt = "gate3e_transformer_rope_124m.pt"
    v2_ckpt = "gate3e_unified_simplex_v2_124m.pt"

    print("Loading 124M checkpoints...")
    m_rope = SimplexLM(arch="transformer_rope").to(device).eval()
    m_rope.load_state_dict(torch.load(rope_ckpt, map_location=device, weights_only=True))

    m_v2 = SimplexLM(arch="unified_simplex_v2").to(device).eval()
    m_v2.load_state_dict(torch.load(v2_ckpt, map_location=device, weights_only=True))

    prompts = [
        "The primary difference between classical mechanics and quantum mechanics is that",
        "In computer science, an algorithm is a step-by-step procedure used to",
        "During the Industrial Revolution, the invention of the steam engine",
    ]

    configs = [
        ("transformer_rope (100% Attn)", m_rope, 1),
        ("simplex_v2 (0% Attn, T=0)", m_v2, 0),
        ("simplex_v2 (0% Attn, T=1)", m_v2, 1),
        ("simplex_v2 (0% Attn, T=2)", m_v2, 2),
        ("simplex_v2 (0% Attn, T=8)", m_v2, 8),
    ]

    for i, p in enumerate(prompts, 1):
        print(f"\n{'=' * 86}\nPROMPT {i}: {p}\n{'=' * 86}")
        for label, model, T in configs:
            t0 = time.perf_counter()
            out = generate(model, enc, p, device, dtype, max_new_tokens=64, pgd_steps=T)
            dt = time.perf_counter() - t0
            print(f"\n[{label} | {dt:.2f}s]\n{out}")


if __name__ == "__main__":
    main()