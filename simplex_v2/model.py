import math
import torch.nn as nn

from .layers import RMSNorm, RoPEAttention, UnifiedSimplexV2Turbo, Block


class SimplexLM(nn.Module):
    """Parameter-matched 124M language model supporting both
    'transformer_rope' (100% Attn) and 'unified_simplex_v2' (0% Attn)."""

    def __init__(
        self,
        arch="unified_simplex_v2",
        vocab_size=50304,
        d_model=768,
        n_layers=12,
        n_heads=12,
        C=64,
    ):
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(vocab_size, d_model)
        blocks = []
        for _ in range(n_layers):
            if arch == "transformer_rope":
                blocks.append(Block(d_model, RoPEAttention(d_model, n_heads), ffn_mult=2.67))
            elif arch == "unified_simplex_v2":
                blocks.append(
                    Block(d_model, UnifiedSimplexV2Turbo(d_model, n_heads, C=C), ffn_mult=1.96)
                )
            else:
                raise ValueError(f"Unknown arch: {arch}")
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # GPT-2 / Llama standard initialization
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.normal_(blk.mixer.out.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.w3.weight, mean=0.0, std=res_std)

        self.head.weight = self.emb.weight

    def forward(self, idx, pgd_steps=1):
        x = self.emb(idx)
        tot_lb = 0.0
        for blk in self.blocks:
            x, lb = blk(x, pgd_steps=pgd_steps)
            tot_lb = tot_lb + lb
        return self.head(self.norm(x)), tot_lb / len(self.blocks)