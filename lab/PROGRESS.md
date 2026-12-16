# NewArchitectureOfAI — Archived early GPU progress

> See the [research timeline](TIMELINE.md) for later evidence and current decisions. This page preserves earlier scores and interpretations. Its old spending estimates, proposed experiments and model rankings are historical.

---

## Current Champion: `NEXUS-7-KDA / NEXUS-7-Clean (3:1)`
- **Code:** `rung15/nexus7_kda.py` (default `--arch nexus7_kda` in `rung2_gpu/train_cuda.py`)
- **Core Idea:** Drops **3 zero-overhead, zero-init upgrades** onto Kimi K3.1 Pro's `3:1 KDA + Gated MLA` backbone (zero extra Triton kernels, `+0.05%` params, **exact same `9.77 GB` VRAM & `24.64 MB` @ 8K state**, **`95.5%` speed (`81.7K tok/s`)** — beats `Kimi-KDA` on **dollars-to-accuracy**!):
  1. **Householder Negative-Eigenvalue Delta Rule** (`beta = 2 * sigmoid(...) ∈ (0, 2)` — unlocks orthogonal state flips `(I - 2 k k^T)` at `0` extra FLOPs)
  2. **Token-Gated Zero-Init Cross-Layer `v_0` Value-Residual** (`v = v_raw + tanh(W_v0(h)) * v0`, strict `0.0` at init — pulls Layer-1 exact tokens only when needed)
  3. **Learnable Log-N Entropy-Stabilized MLA Scaling** (stabilizes NoPE softmax entropy from `1K → 8K+`, `0` extra FLOPs; 68M model learned `alpha = 0.68`)
  *(Optional All-5 `NEXUS-7-KDA` adds zero-init 1-step Dual Surprise Gate + `x_0` skip for a further edge at `1K` & `8K`.)*
- **Optimizer:** `Muon + AdamW` (5-step Newton-Schulz on 2D hidden matrices; AdamW on embeddings/1D gates) → ~1.5–2× faster convergence.

---

## Latest Milestone: 68M Real-GPU Clean Sweep (NVIDIA L40S, 80M Real Code + English Tokens) 🏆
Source: `rung2_gpu/rematch_68m_results.json` (`12L, d=512, V=50304`, `L=1024`, 50% `codeparrot-clean` Python + 50% `fineweb-edu` English, `bf16` + FLA Triton + `torch.compile`, `Muon+AdamW`, cost **`$0.84`**).

| Model (`12L, ~67.6M`, 80M tok) | Code `1K` | Code `4K` | Code `8K` | Eng `1K` | Eng `4K` | L40S Speed | Peak VRAM | State @ `8K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Kimi-KDA-Hybrid` *(Kimi K3.1 Pro)* | 0.8128 | 0.7852 | 0.9595 | 1.2607 | 1.2811 | 85.5K tok/s | 9.76 GB | 24.64 MB |
| **`NEXUS-7-Clean`** *(3 pieces: HH+v0+LogN)* | **0.8021 (-1.3%)** | **0.7698 (-2.0%)** | **0.9343 (-2.6%)** | **1.2488 (-0.9%)** | **1.2641 (-1.3%)** | **81.7K tok/s *(95.5%)*** | **9.77 GB *(+0.01 GB)*** | **24.64 MB *(exact)*** |
| **`NEXUS-7-KDA`** *(All 5 Zero-Overhead)* | **0.8006 (-1.5%)** | **0.7704 (-1.9%)** | **0.9316 (-2.9%)** | **1.2485 (-1.0%)** | **1.2650 (-1.3%)** | 78.8K steady *(92%)* | **9.79 GB *(+0.03 GB)*** | **24.66 MB** |

- **Wall-Clock Dollars-to-Accuracy Win:** `NEXUS-7-Clean` crosses `Kimi-KDA`'s final `80M`-token (`935s`) validation loss at **`~850s` (~9% LESS GPU wall-clock time & cost)**, and finishes **5-for-5 ahead** across both Code & English and `1K → 4K → 8K`!
- **Cut Dead Ends:** Unitary-Torus, `NEXUS-5` scalar-α, `NEXUS-6C`, and `NEXUS-5-KDA`'s slow `Dual-K/Q Latch` (hurt 1K/4K at 68M, cost -15% speed & +1.6 GB VRAM).

---

## Earlier Milestone: NVIDIA A100 8-Layer (`~4.7M`) + Hard Eval Clean Sweep
Source: `rung2_gpu/showdown_8l_cuda_results.json` (identical 3.28M real Python token stream, `Muon+AdamW`, `L=256 → 4,096`).

| Model (8L, `~4.7M`) | Python (`256`) | 16× Python (`4096`) | Multi-File BugFix | Repo Recall (`K=64`) | Zero-Shot English | Zero-Shot Math | RAM @ `4096` | A100 Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Transformer-2026` | 1.599 | 2.339 | 100% | 3.1% | 1.900 | 3.612 | 49.2 MB | fast |
| `Qwen-GDN-Hybrid` | 1.482 | 1.752 | 0% | 0.0% | 1.798 | 3.552 | 12.5 MB | fast |
| `Kimi-KDA-Hybrid` *(Kimi K3.1 Pro)* | 1.435 | 1.682 | 100% | 0.0% | 1.710 | 3.357 | 3.26 MB | 23.5K tok/s |
| **`NEXUS-5-KDA`** *(OURS)* | **1.392 (-3.0%)** | **1.596 (-5.1%)** | **100%** | **12.5% (#1)** | **1.687 (#1)** | **3.127 (-6.9% #1)** | **3.27 MB *(15× less)*** | **20.6K tok/s *(88%)*** |

- **Key Scaling Signal:** Lead over `Kimi-KDA` **5×'d** from 4 layers (`-1.1%`) → 8 layers (`-5.1%` to `-5.9%`).
- **Cut Dead Ends:** Unitary-Torus (hurt bug fixing), `NEXUS-5` scalar-α (TF32 NaN on CUDA, beaten by `NEXUS-5-KDA`), `NEXUS-6C` (2× slower and lost at 8L).

---

## Mac ($0) Piece-by-Piece Ablation of `NEXUS-5-KDA` (8L, `d=128`, `~2.3M`)
Source: `rung15/ablation_nexus5_kda_results.json` (matched `614K` real Python tokens, `Muon+AdamW`, `L=256 → 2,048`, M1 MPS).

| Variant (`8L, ~2.3M`) | Python (`256`) | 4× (`1024`) | 8× (`2048`) | Δ vs Kimi (`2048`) | MPS Speed | `max_gn` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `Kimi-KDA` *(Baseline)* | 1.8264 | 2.0183 | 1.9813 | `0.00%` | 3,171 tok/s | 6.68 | Baseline |
| `+ Dual-K/Q Latch` | 1.7975 | 2.0011 | 1.9612 | **-1.01%** | 2,470 tok/s | 7.33 | **#1 driver** |
| `+ Latch + Novelty` | 1.8035 | 2.0029 | 1.9637 | -0.89% | 2,458 tok/s | 7.33 | Slightly hurt 1× |
| **`+ Latch + v_0` *(no Novelty)*** | **1.7881 (-2.1%)** | 2.0008 | 1.9545 | **-1.35%** | 2,480 tok/s | 7.32 | **Best 1× (simpler)** |
| **`+ Latch + Novelty + v_0` *(Full)*** | 1.7939 | **1.9974** | **1.9489** | **-1.64%** | 2,454 tok/s | 7.32 | **Best 4×/8× OOD** |
| Control: `Kimi-KDA + v_0` only | 1.8221 | 2.0169 | 1.9818 | +0.03% | 3,102 tok/s | 6.67 | Needs Latch to shine |
| `NEXUS-5-KDA` *(no `conv4`)* | 1.8119 | 2.0053 | 1.9666 | -0.74% | 2,466 tok/s | 8.97 | **Keep `conv4`** |
| `NEXUS-5-KDA` *(`chunk_size=64`, 50 steps)* | *exact `0.0000` match* | *exact `0.0000` match* | — | exact parity | 1,442 tok/s | 7.32 | `16` on MPS / `64` in CUDA Triton |

- **Takeaways:**
  - **Latch + `v_0`** is the true core synergy (`v_0` alone is flat, but paired with Latch it doubles the gain).
  - **`conv4` stays:** Removing it erased half the win, spiked gradients (`8.97`), and barely changed speed (`+0.5%`).
  - **`Novelty` is a mild trade-off:** Slightly worse at 1× (`1.7939` vs `1.7881`), slightly better at 4×/8× (`1.9489` vs `1.9545`). Worth keeping toggled (`--no-novelty`) to verify at 50M+ scale.

---

## Budget & Infra Status
- **Cloud Spend:** Rematch L40S run spent **`$0.84`** (**0 active pods** verified).
- **Safe Launcher:** `rung2_gpu/runpod_launch.py` (`queue` expanding want-list, `--max-hourly-usd 0.80`, `--max-budget-usd`, SSH keepalive, auto-skip zombie hosts, `scp` pullback, auto-terminate).
- **CUDA/Triton Trainer Verified (`85K tok/s` on L40S):** `rung2_gpu/train_cuda.py` (`--arch nexus7_kda` default) + `rung2_gpu/triton_ops.py` (`fla.ops.kda.chunk_kda` `bf16` + Householder `beta∈(0,2)` parity verified).

---

## Latest Milestone: Plan 1 — 68M Real GPU Shootout (RTX 5000 Ada, 80M Real Code + English Tokens)
Source: `rung2_gpu/plan1_58m_results.json` (`12L, d=512, V=50304`, `L=1024`, 50% `codeparrot-clean` Python + 50% `fineweb-edu` English, `bf16` + Triton + `torch.compile`, `Muon+AdamW`).

| Model (`12L, ~67.8M`, 80M tok) | Code `1K` | Code `4K` | Code `8K` | Eng `1K` | Eng `4K` | GPU Speed | Peak VRAM | State @ `8K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Kimi-KDA-Hybrid`** *(Baseline)* | **`0.8086`** | **`0.7874`** | `0.9815` | **`1.2572`** | `1.2788` | **`64.1K tok/s`** | **`9.77 GB`** | `24.64 MB` |
| `NEXUS-5-KDA` *(Full: Latch+Nov+v0)* | `0.8152` | `0.8101` | **`0.9700` (-1.2%)** | `1.2632` | **`1.2772`** | `54.7K tok/s` *(85%)* | `11.40 GB` | `24.69 MB` |
| `NEXUS-5-KDA` *(Latch+v0, no Nov)* | `0.8236` | `0.8212` | `0.9829` | `1.2602` | `1.2798` | `53.8K tok/s` *(84%)* | `11.40 GB` | `24.69 MB` |
| `Qwen-GDN-Hybrid` | *NaN @ step 3* | — | — | — | — | — | — | — |

- **Brutal Honest Discovery (Scale Reversal Caught for ~$1!):**
  - At **68M scale**, `Kimi-KDA` beat `NEXUS-5-KDA` on `Code 1K/4K`, `Eng 1K`, speed (`64.1K` vs `54.7K tok/s`), and VRAM (`9.77` vs `11.40 GB`).
  - **Root cause exposed by the `--no-novelty` control:**
    - **Dual-K/Q Latch** (forced 25% key / 18% query smear at init) **hurt** `1K/4K` at 68M, gave `0` gain at `8K` (`0.9829` vs `0.9815`), and caused the entire `-15%` speed & `+1.6 GB` VRAM penalty!
    - **`tanh`-Bounded Novelty Gate** (zero-initialized!) **helped at EVERY code length** (`0.8236 → 0.8152` at 1K, `0.8212 → 0.8101` at 4K, **`0.9829 → 0.9700`** at 8K — beating `Kimi-KDA`'s `0.9815`!) at **~0% speed/VRAM cost**!

---

## Mac ($0) Piece-by-Piece Ablation of Zero-Overhead `NEXUS-7-KDA` (8L, `d=128`, `~2.29M`)
Source: `rung15/ablation_nexus7_kda_results.json` (matched `614K` real Python tokens, `Muon+AdamW`, `L=256 → 4,096` 16×, M1 MPS — **NO slow Latch!**).

| Variant (`8L, ~2.29M`) | `256` (1×) | `1024` (4×) | `2048` (8×) | `4096` (16×) | Mac Speed | `max_gn` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `Kimi-KDA` *(Baseline)* | 1.8257 | 2.0163 | 1.9755 | 2.2141 | 3,176 tok/s | 6.68 | Baseline (`100%`) |
| `+ 1-Step Dual Novelty` | 1.8264 | 2.0198 | 1.9841 | 2.2234 | 3,164 tok/s | 6.68 | Flat alone, synergistic w/ Householder |
| `+ Householder beta∈(0,2)` | **1.8169** | **2.0062** | **1.9652** | **2.2104** | **3,197 tok/s** | **6.61** | **4/4 wins, 0 params, faster!** |
| `+ Token-Gated Zero-Init v_0` | **1.8174** | **2.0093** | **1.9644** | **2.1881** | 3,168 tok/s | 7.72 | **4/4 wins, -0.026 @ 16×!** |
| `+ Log-N MLA Scaling` | **1.8193** | **2.0122** | **1.9721** | 2.2152 | **3,176 tok/s** | **6.67** | **3/4 wins, 0% cost** |
| `+ Zero-Init x_0 Skip` | 1.8173 | 2.0160 | 1.9835 | 2.2207 | 3,194 tok/s | 6.68 | Helped 1×, hurt 8×/16× alone |
| `NEXUS-7-Clean` *(3 pieces: HH+v0+LogN)* | 1.8140 | 2.0077 | 1.9643 | 2.2009 | 3,136 tok/s | 7.63 | 4/4 wins (`98.7%` speed) |
| **`NEXUS-7-KDA` *(All 5 Zero-Overhead)*** | **1.8066** | **2.0001** | **1.9491 (-1.34%)** | **2.1889 (-1.14%)** | **3,121 tok/s *(98.3%)*** | 7.63 | **#1 OVERALL — matches NEXUS-5-KDA @ +27% speed & 0 Latch VRAM!** |

---

## Historical proposals · superseded by completed work

The [scaling runs](../rung2_gpu/stage4_scaling_results.json) reached 164M and [GDN training](../rung2_gpu/stage3_chinchilla_results.json) completed after the stability fix. The proposals below are retained for provenance.

- **Scale Proof (`120M`–`150M`, `500M` tokens, `~$3–$5`):** Prove the `NEXUS-7-Clean` / `NEXUS-7-KDA` scaling curve (`2.3M → 68M → 150M`) vs `Kimi-KDA` and `Transformer-NoPE` on 500M real Code + English tokens.
- **Optional $0 Mac Task:** Clean up `Qwen-GDN`'s `bf16` NaN (replace unbounded `SiLU` output gate or check `ALiBi` backward) + prepare clean public repo & scaling charts.
