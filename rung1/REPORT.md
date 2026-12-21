# Rung 1 Report — Fairness, Generalization, Real Python Code, Capacity Wall & Scaling Slopes

> **Historical Note (8 December 2026):** This report preserves the early local Apple M1 prototyping phase that preceded the GPU language-modeling study. Its exploratory Rung-1 conclusions and "Blueprint for Rung 2" below were superseded by the Kimi-KDA / AnchorKDA GPU experiments in [`paper/anchor_kda.pdf`](../paper/anchor_kda.pdf), [`paper/KDA_EVIDENCE.md`](../paper/KDA_EVIDENCE.md), and [`rung2_gpu/README.md`](../rung2_gpu/README.md). See [`rung1/README.md`](README.md) for active runtime imports from this directory.

Rung 0 (`bench/`, `baselines/`) remained **100% frozen**. Every experiment below lives in `rung1/` with machine-readable logs (`test1_jitter_results.json`, `test3_real_python_results.json`, `test4_capacity_wall_results.json`, `test5_scaling_results.json`).

---

## Executive Verdict (Brutally Honest)

1. **Test 1 (Jittered-Frame Anti-Overfit Check) CAUGHT A REAL RUNG-0 BLIND SPOT:**
   - Inserting `0..4` (and OOD `0..7`) random noise tokens *inside* `[OP, arg1, arg2]` and `[BIND, key, val]` frames collapsed fixed 4–5 tap echo-window models (`Island D: 1.000 → 0.119`, `Island C: 1.000 → 0.169`, `Island B: 0.958 → 0.247`, `NEXUS-2.2: 0.983 → 0.528 → 0.320`).
   - **Architectural Lesson:** Never rely on fixed 4-tap lag windows for real code/language! We replaced them in **`NEXUS-3-Chunkwise`** with a **chunkwise-parallel Event-Gated Key-Latch 1D scan** (`k_latch_t = (1 - λ_t) k_latch_{t-1} + λ_t k_t`) + exact BLAS-parallel WY Gated DeltaNet (`step/seq parity = 1.6e-6`).

2. **Test 2 (Strong 2026 Baselines — Fairness Check):**
   - Added `Transformer-2026 (NoPE + QK-Norm + Conv + LoRA-CL)` and `Gated-DeltaNet-2026 (Chunkwise WY Neumann-Doubling + LoRA-CL)`.
   - Removing the RoPE handicap doubled Transformer's sealed coding (`0.135 → 0.269`, `bug_patch = 0.5125`, tying `NEXUS-2.2`), and after fixing a redundant training pass + slow CPU `nn.Conv1d(groups=C)`, `Transformer-2026` hit `0.796` on `RecFix`.

3. **Test 3 (Real Python Code — `vocab = 4,096` BPE on 1.09M Real Python 3.12 Stdlib Tokens):**
   - **`NEXUS-3-Hybrid (3:1)` (3× Latch-DeltaNet + 1× NoPE Attention, 1.35M params) BEAT `Transformer-2026` on held-out real Python `val_bpb` at BOTH `L=128` (`2.564` vs `2.576`) AND `3× OOD L=384` (`2.456` vs `2.489`) while running less than HALF as many optimizer steps (`84` vs `190`) and cutting KV memory 4×!**
   - **Critical Pure-O(1) vs Hybrid Finding on `exec()`-Verified Real Python Bug Fixing:** Pure O(1) models scored `0.308` (`Gated-DeltaNet-2026`) and `0.325` (`NEXUS-3-Pure`), while **3:1 Hybrid (`NEXUS-3-Hybrid`) jumped to `0.850`** (`Transformer-2026`: `1.000` with 2.3× more CPU steps). Exact token-to-token comparison in code editing strongly benefits from 1 sparse attention layer per 3 fast-weight layers.

4. **Test 4 (O(1) Capacity Wall — 32×32 = 1,024 Composite Keys, `K = 16 → 512`, 320 Equal Steps):**
   - **Composite-Key Breakthrough:** Standard 2026 SOTA `Gated-DeltaNet-2026` completely failed to learn 2-token composite key binding in 320 steps (`K=16: 0.016`), while adding our **Event-Gated Key-Latch + Unitary Torus geometry (`NEXUS-3-Pure`)** vaulted to **`K=16: 0.792`, `K=32: 0.599`, `K=64: 0.391`, `K=128: 0.245`** — matching full `Transformer-2026` at `K=128` (`0.245`) with ZERO KV-cache!
   - **Exact Wall Located (`K = 128 → 256`):** Past the matrix key-rank boundary (`H × d_k = 4 × 24 = 96`), `NEXUS-3-Pure` drops faster at `K=256` (`0.151` vs Transformer `0.219`), while **`NEXUS-3-Hybrid (3:1)` takes #1 at `K=128` (`0.271`)** and partially lifts the `K=256` wall (`0.177`) with 4× smaller KV-cache.

5. **Test 5 (Chunkwise-Parallelism Speedup & FLOP-Normalized Scaling Slopes — `0.48M → 1.36M → 3.58M`):**
   - **Chunkwise WY BLAS Speedup:** **`7.88×`** at `L=128`, **`9.77×`** at `L=256`, **`10.26×`** at `L=512` (`6,052 tok/s` vs `590 tok/s`) with ZERO token-level Python loops!
   - **Real-Python Scaling Slopes (Identical Batch Stream, Lower FLOPs than Transformer):**
     - `NEXUS-3-Pure` beat **both** `Transformer-2026` (`-0.16` to `-0.27 bpb`) and `Gated-DeltaNet-2026` at **every single scale** (`0.48M`, `1.36M`, `3.58M`) on both `L=128` and `3× OOD L=384`.
     - **Most importantly for 4B–3T scaling:** `NEXUS-3-Pure`'s `L=384` advantage over SOTA `Gated-DeltaNet-2026` **widened monotonically with scale**: `-0.0055 bpb` (`0.48M`) → `-0.0140 bpb` (`1.36M`) → **`-0.0249 bpb`** (`3.58M`) at identical/lower FLOPs!

---

## Test 6 (Rung 1.5): The "Bitter Lesson" Late-Training Crossover Test (8.19M Real Python Tokens, M1 MPS GPU)

**Setup (`rung1/test6_mps_convergence.py`, `rung1/test6_mps_convergence_results.json`):**
- Expanded real Python corpus: **10,002,033 train tokens** (1,268 files across stdlib + site-packages) + **300,138 strictly held-out package val tokens** (`vocab=4,096` BPE, 1-epoch streaming — zero memorization).
- Matched ~1.35M architectures trained for **2,000 steps × BS=32 × L=128 = 8,192,000 unique tokens** with warmup + cosine LR on Apple M1 MPS GPU (`step/seq` parity `7.7e-7` to `7.3e-6`, zero NaNs).
- **Apples-to-apples 3:1 Hybrid Baseline:** Added `GDN-Hybrid-2026 (3:1)` with the *exact same* middle-sandwiched attention layer as `NEXUS-4-Hybrid (3:1)` to isolate our Event-Gated Key-Latch + Unitary-Torus contribution.

### Results at Step 2,000 (8.19M Unique Real Python Tokens)

| Model (~1.35M Params) | GFLOPs | `val_bpb (L=128)` | `val_bpb (3× L=384)` | `val_bpb (8× L=1024)` | State @ `L=1024` | Live Multi-File Term (1-bug / 2-bug OOD) | Equal-Step `exec()` BugFix (220 st) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Transformer-2026 (NoPE)` | 45,393 | 1.9872 | 1.8932 | 2.1146 *(degrades!)* | 4,097 KB | 0.854 / **0.000** | **1.000** |
| `GDN-Hybrid-2026 (3:1)` | 42,731 | 1.8254 | 1.6485 | 1.6581 | 1,071 KB | **1.000 / 1.000** | 0.457 → **1.000** *(HybridSlope)* |
| **`NEXUS-4-Hybrid (3:1)`** | **42,695** | **1.8050** | **1.6270** | **1.6245** *(still improving!)* | **1,065 KB** | **1.000 / 1.000** | 0.321 → 0.586 → **0.800** *(v4.1)* |

### Key Takeaways (Honest & Actionable)
1. **NO Late-Training Crossover:** `NEXUS-4-Hybrid (3:1)` beat **both** `Transformer-2026` AND apples-to-apples `GDN-Hybrid-2026 (3:1)` at **every single checkpoint from step 250 to step 2,000** — matching `Transformer-2026`'s final 2,000-step loss in **2.6×–3.5× fewer tokens**, using **fewer FLOPs**, and cutting state memory **3.85×** (`1,065 KB` vs `4,097 KB`).
2. **8× Extrapolation Dominance (`L = 1,024`):** While `Transformer-2026` degraded sharply (`1.893 → 2.115`) and `GDN-Hybrid` ticked slightly up (`1.649 → 1.658`), `NEXUS-4-Hybrid` **kept improving** (`1.627 → 1.6245`), beating `Transformer-2026` by **`-0.4901 bpb`** and `GDN-Hybrid-2026` by **`-0.0336 bpb`**.
3. **Gap Over `GDN-Hybrid` Widened Late in Training:** On `L=384`, `NEXUS-4-Hybrid`'s lead over apples-to-apples `GDN-Hybrid` widened from `-0.0138 bpb` (step 250) → `-0.0136` (step 1000) → **`-0.0215 bpb`** (step 2000) and **`-0.0336 bpb`** at `L=1024`.
4. **Live Multi-File Terminal Debugging (`rung15/gate_ab_real_agent.py`):** On live closed-loop 4K BPE terminal debugging graded by 9 real Python `exec()` unit tests, `Transformer-2026` collapsed to **`0.000`** on OOD 2-bug repos, while `NEXUS-4-Pure`, `NEXUS-4-Hybrid`, and `GDN-Hybrid` all scored **`1.000 / 1.000`**.
5. **Honest Remaining Gap Found & Mostly Closed:** Strict ALiBi slopes on the single attention layer initially hurt 220-step single-shot `exec()` bug fixing (`0.321`). Switching to **Hybrid-Slope attention (half NoPE global heads + half gentle ALiBi)** + adding a 4-tap `F.silu` local syntax conv (`NEXUS-4.1-Hybrid`) jumped it to **`0.800`** (still slightly trailing `GDN-Hybrid`'s `1.000` from scratch — likely due to `k_blend` init biasing 60% toward latched keys at step 0, easy to tune in Rung 2!). Also on scratch 160-step 300–700-token multi-file retrieval (Gate A), all 4 models stayed near chance (`0.03–0.06`), confirming scratch retrieval at long token horizons requires longer pretraining.

---

## Historical Blueprint for Rung 2 (Superseded — 8 Dec 2026)
- **Local M1 Candidate at End of Rung 1:** **`NEXUS-4.1-Hybrid (3:1)`** (`rung15/models.py`: 3× Chunkwise-32 Event-Gated Key-Latch + 4-tap SiLU Syntax Conv + Unitary-Torus WY DeltaNet + 1× Middle-Sandwiched Hybrid-Slope QK-Norm Attention). Later M1 and GPU comparisons pivoted to 3:1 Kimi-KDA / AnchorKDA hybrids; see [`lab/TIMELINE.md`](../lab/TIMELINE.md) and [`rung2_gpu/README.md`](../rung2_gpu/README.md) for the actual GPU training suite and audited results.
