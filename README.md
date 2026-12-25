# spinor-llg-bench

Independent PyTorch + custom fused Triton CUDA reconstruction and controlled ablations of:

1. **`carbonbrain/`** — `@cirnosad`'s **Looped SU(2) / $S^2$ Strang-Split Cayley LLG + Spin-Glass Glial + $O(T)$ Associative Householder-WY** architecture (zero LayerNorm / RMSNorm / RoPE), tested head-to-head against strictly parameter- and state-matched **Standard RoPE GPT**, **Looped RoPE GPT**, and canonical **Looped Gated-DeltaNet + RMSNorm** (sharing the exact same fused Triton Householder-WY kernel).
2. **`loxo_rel/`** — A first-principles reconstruction of **Loxo-Rel** (projective $\mathrm{SL}(2,\mathbb{C})$ loxodromic relative positional encoding + $U(1)$-covariant polar phase-coherent complex attention) vs. standard RoPE across 3 synthetic extrapolation/recall tasks.

All experiments were run on a single NVIDIA RTX 3080 (10 GB).

---

## Key Controlled Findings (`carbonbrain/`)

### 1. SU(2) Cayley LLG + Glia vs. Canonical Looped Gated-DeltaNet + RMSNorm

Both models share the **exact same** fused Triton Householder-WY kernel, state matrix size, parameter count (within 0.7%), stochastic depth $K$, fixed-point loss, and 1-tick contraction hinge.

| Benchmark | `LoopedGDN_RMSNorm` (Canonical DeltaNet) | `LoopedGDN_Precess` (+ $R(\omega t)$) | `AssocHouseholderLLGv2` (SU(2) LLG + Glia) |
|---|---:|---:|---:|
| **War & Peace Val 1× → 16×** (`L=128 → 2048`, ~450K params) | **1.725 → 1.683 bpb** *(−0.043 drift, 74.6s)* | 1.736 → 1.698 bpb *(100.3s)* | 1.762 → 1.727 bpb *(−0.035 drift, 102.6s)* |
| **War & Peace Test 1× / 4× / 16×** | **1.858 / 1.815 / 1.833** | 1.857 / 1.819 / 1.842 | 1.891 / 1.854 / 1.868 |
| **Lyapunov $\lambda_L$ (raw / kick rec@12)** | `+0.095` (`-757%`) | `+0.092` (`-742%`) | **`-0.021` (`+68.8%`)** |
| **Activation Outlier Ratio ($S_{\text{raw}}$)** | `10.08×` | `11.80×` | **`1.73×`** ($\sqrt{3}$ unit-sphere ceiling) |
| **Zero-Cal Quantization ($\Delta$W8A8 / $\Delta$W4A8)** | `+0.0031` / `+0.214` | `+0.0030` / `+0.224` | **`-0.0001` / `+0.129`** *(40% lower W4A8 loss)* |
| **EVAL mod 5 ID** (~115K params, 6,000 steps, `K=6`) | 95.9% | 95.6% | **99.0%** |
| **EVAL mod 5 OOD (7–10 ops)** (`K=6` / best-$K$) | 53.7% / 60.0% | 52.6% / 59.9% | **79.6% / 80.2%** *(+25.9 pp @ K=6)* |
| **EVAL mod 5 Depth-10 / Depth-12** (`K=6`) | 41.6% / 28.8% | 40.6% / 31.6% | **70.2% / 55.2%** *(+28.6 / +26.4 pp)* |

*(For reference, parameter-matched `LoopedGPT_StochK` hit `99.2% ID / 37.0% OOD / 30.0% Depth-10` on `EVAL mod 5`, and `StandardGPT` collapsed by `+3.32 bpb` at 16× context on War & Peace.)*

### What this separates (signal vs. hype)
- **Raw byte-LM perplexity & 16× negative context drift belong to Gated-DeltaNet, *not* SU(2) LLG.** Canonical `LoopedGDN_RMSNorm` beat `AssocHouseholderLLGv2` at every context length (1× through 16×) while training 27% faster; adding complex precession slightly hurt byte-LM BPB and added nothing on `EVAL mod 5`.
- **Deep algorithmic OOD generalization (`EVAL mod 5`), guaranteed Lyapunov contraction ($\lambda_L < 0$), and outlier-free quantization *are* genuinely driven by the compact $S^2$ / SU(2) Cayley LLG dynamics.** Even on top of identical Gated-DeltaNet recurrence, swapping Euclidean residual + RMSNorm + SwiGLU for SU(2) Cayley LLG + Glia added **+25.9 pp OOD**, **+28.6 pp Depth-10**, and **+26.4 pp Depth-12** while escaping the training saddle ~3× faster.
- **Honest caveat on deep $K$-extrapolation (`K=14 → 20`):** On `EVAL mod 5` (trained with weaker contraction weight), `AssocHouseholderLLGv2` peaked at `K=6..10` (`80.2%`) and drifted down to `59.1%` at `K=20`, whereas `LoopedGDN_RMSNorm` stayed flatter (`56.8%` at `K=20`, still behind LLG).

### 2. Custom Fused Triton Kernels (`carbonbrain/triton_kernels.py`)
Three custom Triton forward + exact analytical backward kernels (verified to `~1e-7` against sequential PyTorch):
- **`triton_chunkwise_householder_wy`**: Register-resident inter-chunk state + exact $2\times 16$ block triangular inversion — **15.1×** (`T=128`), **44.6×** (`T=512`), and **60.7×** (`T=2048`) faster than PyTorch; end-to-end **13.3× faster** and **2.0× less VRAM** at `T=4096`.
- **`triton_strang_cayley_llg`**: Fused Strang-split Cayley rotations on $S^2$ + analytical backward.
- **`triton_causal_exp_ema`**: Coalesced register-resident causal EMA forward + reverse-time analytical backward.
- **CUDA-Graph $O(1)$ Streaming (`step_token`)**: `472.8 B/s` at `K=6` (`~709 B/s` at `K=4`) in a constant `159 KB` recurrent state (`0.00e+00` parity error vs. parallel forward).

---

## Key Findings (`loxo_rel/`)

3-seed comparison (`3L / d=64 / 4H`, ~150K params, 900 steps) of standalone projective $\mathrm{SL}(2,\mathbb{C})$ **Loxo-Rel** attention (`softmax(|Z|)` + unit phasor + chiral envelopes $a^\pm(\Delta) = \sqrt{2\sigma(\mp 2\gamma_h\Delta)}$) vs. standard RoPE and ablations:

| Task (Train → 2× OOD) | `rope` | `loxo_collapsed` (real softmax) | `loxo_gamma0` ($\gamma=0$) | **`loxo_rel` (full)** |
|---|---:|---:|---:|---:|
| **Relative-Offset** (`64 → 128`) OOD Acc / Loss | 89.7% / 0.674 | 81.7% / 1.520 | 89.4% / 0.536 | **98.6% / 0.065** *(10× lower loss)* |
| **Associative Recall** (`24 → 48`) ID / OOD | 33.7% / 31.2% | 53.8% / 52.2% | 77.9% / 74.2% | **81.4% / 75.7%** |
| **Cyclic $\mathbb{Z}_4$** (`32 → 64`) ID / OOD | 35.4% / 29.9% | 34.4% / 29.8% | 41.0% / 33.1% | **45.6% / 35.4%** |

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Verify Triton kernels, causality, S^2 invariance, and O(1) streaming parity
cd carbonbrain
python tests_v2.py

# 2. Download War & Peace corpus (Project Gutenberg) and run Gated-DeltaNet vs SU(2) LLG ablations
python download_data.py
python bench_gdn_vs_llg_bytelm.py
python bench_gdn_vs_llg_eval.py

# 3. Run standalone Loxo-Rel vs RoPE benchmark (~40s on GPU with --fast)
cd ../loxo_rel
python loxo_rel_benchmark.py --fast
```

Pre-computed JSON metrics and interactive HTML comparison charts are included in `carbonbrain/results/` and `loxo_rel/results/`.
