# UnifiedSimplexV2

**Row-Stochastic Concept Simplex Operators for 0%-Attention Sequence Modeling and Test-Time Multi-Hop Reasoning**

**Author:** WONG SZE LAM (The Chinese University of Hong Kong)  
**Paper:** [PDF (`paper/main.pdf`)](paper/main.pdf) | [LaTeX Source (`paper/main.tex`)](paper/main.tex)

`UnifiedSimplexV2` is a **0%-attention, $O(1)$-memory** sequence architecture that replaces softmax self-attention with a learned, causal, row-stochastic Markov transition operator $S_t \in \mathbb{R}^{K \times K}$ over a shared concept probability simplex $\Delta^K$. Inside every layer, the model runs $T$ parallel steps of damped Personalized PageRank / Mirror Descent with a strict $L_1$ Banach contraction guarantee ($L = 1 - \eta\alpha < 1$), enabling native test-time reasoning depth scaling without emitting extra Chain-of-Thought tokens.

---

## Highlights

- **Contractive Multi-Hop Latent Reasoning:** Executes $T = 1 \to 8+$ Markov hops per layer strictly within $\Delta^K$, guaranteeing convergence with zero text collapse at $4\times$ training steps.
- **Dual-Channel Selective Overwrite Memory:** Combines per-concept selective overwrite gating with an unconstrained signed register $U_t \in \mathbb{R}^{K \times K}$ and a SiLU output gate.
- **Zero-Graph-Break Fused Triton Kernels:** Backed by two custom Triton operators registered via `torch.library.custom_op` for full-model `torch.compile`:
  - **Kernel A (`_simplex_scan`):** Fused inter-chunk $(S, U, m)$ forward/backward recurrence scan.
  - **Kernel B (`_simplex_hop`):** SRAM-resident intra-chunk causal hop with FlashAttention-style backward recomputation (zero $C \times C$ HBM materialization).

---

## Verified 5-for-5 Single-GPU Scoreboard (vs. FlashAttention-2 RoPE)

All $124\text{M}$-parameter language modeling experiments were run on a single NVIDIA L4 (24GB) GPU against a parameter-matched FlashAttention-2 RoPE Transformer (`123.59M` vs. `123.57M` params) on FineWeb-Edu.

| Validation Pillar | RoPE Transformer (`100%` Attn) | `UnifiedSimplexV2` (`0%` Attn) | Result |
| :--- | :---: | :---: | :---: |
| **1. Token-Matched Scaling (124M, 32.8M tok)** | `369.14` ID / `484.76` OOD | **`292.17` ID / `279.11` OOD** | **`-76.97` ID / `-205.65` OOD PPL** |
| **2. Equal-GPU-Time Pretraining (`N=8192`, 600s)** | `208.29` ID / `220.89` OOD | **`190.99` ID / `191.70` OOD** | **`-17.30` ID / `-29.19` OOD (`18x` less drift)** |
| **3. OOD Multi-Hop Reasoning (D=4 / D=8 / D=16)** | `13.3%` / `11.7%` / `3.3%` | **`98.0%` / `86.3%` / `34.0%`** | **`10.3x` accuracy at unseen Depth 16** |
| **4. Verbatim Recall (MQAR 4x len / 2x density)** | --- | **`99.83%` / `98.75%`** | **Exact $O(1)$ selective-overwrite memory** |
| **5. Long-Context Decode & Cache VRAM (`N=32K`)** | `6.145 ms/tok` (`384 MB`) | **`0.250 ms/tok` (`0.76 MB`)** | **`24.59x` faster / `505x` less VRAM** |

### Wall-Clock Throughput Crossover (`124M`, NVIDIA L4)

| Pretraining Context (`N`) | RoPE (`tok/s`) | `UnifiedSimplexV2` (`tok/s`) | Speed Ratio | Equal-Time Winner (`600s`) |
| :---: | :---: | :---: | :---: | :---: |
| `512` | `33,241` | `17,028` | `1.95x` | RoPE |
| `2048` | `30,541` (`-8%`) | `18,369` (`+8%`) | `1.66x` | RoPE (`-20.5 PPL`) |
| **`8192`** | **`25,752` (`-23%`)** | **`18,458` (flat)** | **`1.39x`** | **`UnifiedSimplexV2` (`-17.3` ID / `-29.2` OOD)** |

---

## Quick Start

### 1. Environment Setup

Requires Python 3.10+, CUDA 12.1+, PyTorch 2.4+, and Triton 3.0+.

```bash
git clone https://github.com/desmondwsl/unified-simplex-v2.git
cd unified-simplex-v2
pip install -r requirements.txt
```

### 2. Reproduce Gate 3E (`124M` Wall-Clock Crossover at `N=8192`)

```bash
python benchmarks/gate3e_wallclock_8k.py
```

- Streams and caches ~68M FineWeb-Edu BPE tokens on the first run (`fineweb_edu_68m.pt`).
- Runs a strict 600-second equal-GPU-time race for `transformer_rope` and `unified_simplex_v2` (~21 minutes total on an NVIDIA L4).
- Prints the ID (`8K`) / OOD (`16K`) scoreboard, wall-clock convergence curve, and test-time PGD scaling table (`T = 0, 1, 2, 4, 8`).

### 3. Run Side-by-Side 124M Text Generation

```bash
python scripts/generate_124m.py
```

---

## Roadmap (`Simplex-Next`)

- [x] **Gate 1:** MQAR recall (`99.83%`) & OOD Depth-16 Pointer Chasing (`34.0%`).
- [x] **Gate 2:** 124M token-matched scaling (`-76.97` ID / `-205.65` OOD PPL).
- [x] **Gate 3B:** $24.59\times$ faster $32\text{K}$ decode with $505\times$ less VRAM.
- [x] **Gate 3E:** Equal-GPU-time wall-clock victory at `N=8192`.
- [ ] **Frontier Ablation:** 3:1 `Simplex-Hybrid` vs. 3:1 `Gated DeltaNet-Hybrid` at 124M.
- [ ] **Gate 4:** $1\text{B}+$ pretraining (`Simplex-Next`: 3:1 Hybrid + MLA + Sparse MoE + Adaptive Latent-Hop RL) and MMLU / GSM8K / RULER / LongBench evaluation.

---

## Citation

```bibtex
@article{unifiedsimplexv2_2026,
  title   = {UnifiedSimplexV2: Row-Stochastic Concept Simplex Operators for 0\%-Attention Sequence Modeling and Test-Time Multi-Hop Reasoning},
  author  = {Wong, Sze Lam},
  journal = {arXiv preprint},
  year    = {2026}
}
```