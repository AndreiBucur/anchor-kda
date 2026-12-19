# AnchorKDA in 3 Minutes (Plain-English Explainer)

*New to linear-attention hybrids or want the intuition before diving into the equations? This short guide walks through what we built, what actually worked, and the two surprises we found when we tried to break our own results. For full equations, tables, and proofs, see [paper/anchor_kda.pdf](paper/anchor_kda.pdf).*

---

## 1. The Problem: Standard AI Models Burn Memory on Long Prompts

A standard Transformer (like classic GPT architectures) stores a growing **KV cache** for every layer and every past token. Read a 16,000-token document, and the memory footprint grows linearly with length.

Modern **3:1 hybrid models**—like **Kimi-Linear** (Kimi Delta Attention + compressed NoPE attention) and **Qwen3-Next** (Gated DeltaNet + gated attention)—solve this by replacing 3 out of every 4 full-attention layers with fast **recurrent linear-attention layers** that compress history into a fixed-size memory matrix.

In our controlled 68M experiments at 16K context (`B=1`), that cuts persistent state from **576.0 MiB** (full Transformer) down to **48.6 MiB** (**11.8× smaller**, or **15.6× smaller** under uniform `bf16` caches).

Even so, when you train these 3:1 hybrids on 1,024-token windows and evaluate them on 4,000–16,000 tokens, prediction quality drifts. We wanted to test two tiny upgrades—and figure out *why* they help.

---

## 2. What We Added (~20 Lines of PyTorch, <0.07% Extra Params, Zero Extra State)

On top of local 3:1 **Kimi-KDA** (and **Qwen-GDN**), we tested two main additions (plus one secondary write-rate test):

1. **A signed shortcut from Layer 0's values (`v0`):**
   Every deeper recurrent layer gets a tiny learned gate (`tanh`, between `-1` and `+1`) that lets it add—or **subtract**—a token-specific slice of the very first recurrent layer's values (`v0`). The gate starts at exact `0`, so at step 0 the model behaves identically to the baseline. Because `v0` is computed on the fly for the current token, it adds **zero extra KV-cache memory**.
2. **Reference-anchored Log-N attention scaling:**
   In the remaining 1-in-4 full-attention layers (which have no positional embeddings), softmax attention spreads over too many past tokens as sequences grow past 1,024. Scaling queries up gently with `log(position)` sharpens attention back down, using just **1 learnable number per attention head** (8 to 48 total parameters).

*(We also tested widening the recurrent write rate `beta` from `(0, 1)` to `(0, 2)` following Grazzi et al.; alone it hurt long-context language modeling, and removing it from AnchorKDA barely changed loss—within `0.0019 bpb`—so it is not what drives the language-modeling gains.)*

---

## 3. What Happened Across Sizes & Architectures

We trained matched models at **20M** (300M tokens), **68M** (1B tokens, two seeds + Qwen-GDN transfer + both Transformer++ NoPE and a strong **Transformer++ RoPE+YaRN** baseline), and **164M** (1.5B tokens), plus a plain-AdamW check.

![Three-Scale Training Study](paper/figures/fig1_scaling_law.png)
*Lower `bpb` (bits per byte) = better language modeling; higher LAMBADA % = better final-word prediction.*

- **Consistent language-modeling gains:** AnchorKDA beat our local Kimi-KDA baseline across all 28 Muon comparisons (20M–164M), all 7 plain-AdamW horizons, and transferred cleanly to local Qwen-GDN (`-0.1215 bpb` at 16K code) with `<0.07%` extra parameters and `<1%` training speed difference.
- **Beats a param-matched 68M RoPE+YaRN Transformer++ at 11.8× smaller KV cache ([`paper/rope_tf_1b.json`](paper/rope_tf_1b.json)):** On the exact same 1.0B-token corpus, 68M AnchorKDA beats a strong RoPE+YaRN Transformer++ (`576.0 MiB` vs `48.6 MiB` 16K state) across every benchmark: **`-15.0%`** WikiText-103 perplexity (`60.28` vs `70.93`), **`+2.31 pp`** full LAMBADA (`17.76%` vs `15.45%`; `737` vs `1,444` PPL), higher PIQA/HellaSwag/ARC-E, and **`-0.0756 bpb`** (`0.5667` vs `0.6423`) on strictly leak-free 16K single-document Python Code (**`-0.0568 bpb`** on English).
- **Full LAMBADA-OpenAI (all 5,153 official test items):** Exact final-word accuracy rose by **+2.89 percentage points** at 68M (`14.87% → 17.76%`, cutting word perplexity nearly in half from `1,388 → 737`) and **+3.01 pp** at 164M (`19.12% → 22.12%`, PPL `545 → 302`).

---

## 4. Two Surprises When We Tried to Disprove Ourselves

Good science means trying to break your own claims. Running strict controls uncovered the two most interesting lessons in the paper.

### Surprise #1: Most of the raw 16K win is just inference-time attention temperature

We evaluated frozen checkpoints on the **exact same final 512 tokens** as context grew from 1K to 16K, and tried giving the *unmodified* baseline Kimi-KDA a free, parameter-free **fixed Log-N** multiplier at inference (no retraining).

![Checkpoint Interventions, Identical-Target 16K Control, Entropy & Full LAMBADA](paper/figures/fig5_tier_a_causal.png)
*Look at Panel A (top-left): deeper downward bars mean bigger improvement over unscaled Kimi-KDA.*

- **The honest result:** Simply turning on fixed Log-N at inference recovers **~70–85%** of the baseline's 16K gap at 68M—and on 164M 16K code, unmodified Kimi-KDA with fixed Log-N (`0.5385 bpb`) actually **beats** trained AnchorKDA with learned slopes (`0.5626 bpb`).
- When **both** models get the exact same fixed Log-N rule (purple vs. light blue in Panel A), AnchorKDA still leads at 68M code (`-0.0365 bpb`) and on English at both scales, while the 164M code gap (`-0.0137 bpb`) has a 95% confidence interval that crosses zero (`[-0.0303, +0.0020]`).
- **Takeaway:** Long-context hybrid papers should always compare against a common fixed-temperature baseline on identical targets so runtime temperature scaling isn't mistaken for a training breakthrough. Moreover, on a newly built **strictly 0%-overlap, 100% single-document 16K pool** (`19` Python + `20` English documents, `0` `<|endoftext|>` boundaries, [`paper/clean_single_doc_68m_164m.json`](paper/clean_single_doc_68m_164m.json)), AnchorKDA still beats Kimi-KDA across **all 4 scale × domain cells** under common fixed Log-N (`-0.0594` / `-0.0370 bpb` at 68M; `-0.0170` / `-0.0382 bpb` at 164M), with both models extracting `+0.20–0.32 bpb` of real-vs.-foreign 16K prefix signal.
- **3-seed clean 2×2 separation & training-free SWLA (`paper/factorial_2x2_200m.json`, `paper/swla_niah.json`):** A zero-confound **3-seed** 2×2 matched-init factorial at 200M (`12` checkpoints across seeds `42, 137, 2026`: `B01–B06, B13–B18`) confirms `v0` drives **`94.3%`** of the 1K gain (`3/3` seeds) and cuts 16K single-document loss by **`-0.0356` Code / `-0.0159` Eng** under fixed Log-N (`3/3` seeds), matching native trained `signed_logn` (`0.6781/1.5060` vs `0.6801/1.5046`) without 1K calibration drift. Pairing training-free SWLA with fixed Log-N (Liu et al., 2026) rescues NoPE-trained Kimi-KDA 16K NIAH from `0.0%` to `5.6%` (68M) and `14.4%` (164M, exceeding 1K `12.2%`), whereas trained affine Log-N can interfere with training-free SWLA at 164M. **Best practical recipe:** train with signed `v0` alone, keep sparse NoPE MLA unscaled in pretraining, and apply fixed Log-N (plus SWLA for retrieval) at inference.

### Surprise #2: Why the `v0` shortcut actually works (3-seed matched-init proof)

To isolate `v0` completely (turning Log-N and `beta in (0,2)` **off**), we trained 6 matched 68M variants across **3 random seeds** (18 checkpoints) for 200M tokens starting from **cryptographically identical initial weights and identical training batches**:

| Variant (68M, 200M tokens, 3-seed mean) | 1K Loss (`bpb` ↓) | Share of Gain | Plain-English Lesson |
|---|---:|---:|---|
| Baseline KDA (no `v0`) | `1.01156` | `0%` | Reference |
| **Detached (`stopgrad` on `v0`)** | `1.01281` | **`-8.0%`** | Same forward shortcut, only blocks backward gradient to Layer 0 → **wipes out 100% of the gain (3/3 seeds)** |
| Static signed scalar (`tanh(b)`) | `1.00200` | `61.8%` | One constant per head already captures ~62% of the win |
| **RWKV-7 Convex `[0,1]` lerp (`C01–C03`)** | `1.00095` | `68.6%` | Convex interpolation loses to signed `tanh` on **3/3 seeds** (`-0.00486 bpb`) & fails to reduce Layer-0 anisotropy (`0.3983`) |
| Positive-only (`max(0, tanh)`) | `1.00005` | `74.4%` | Loses to signed `tanh` on 3/3 seeds (ReLU also loses at 40M) |
| **Signed dynamic (`tanh`)** | **`0.99609`** | **`100%`** | **-1.53% loss (3/3 seeds); learns 59–71% negative gates** |

![18-Checkpoint Mechanism Law and RoPE+YaRN Single-Doc 16K](paper/figures/fig6_mechanism_and_rope.png)

Two real scientific takeaways jump out of this table:
1. **Negative gates matter in KDA—opposite of standard Transformers and stronger than RWKV-7's `[0,1]` lerp.** In standard softmax Transformers (SATFormer, TMLR 2026), positive-only ReLU gates beat signed `tanh`. In KDA linear-attention layers, signed `tanh` beats RWKV-7 convex `[0,1]` interpolation (`-0.00486 bpb`, `3/3` seeds), `max(0, tanh)` (`25.6%` of the gain comes from negative gates), and ReLU.
2. **Gradient *direction* drives the gain—by de-anisotropizing Layer-0 values while deeper layers cancel redundancy.** Blocking only the backward gradient through `v0` destroys the entire benefit on all 3 seeds, and 5M-token switches confirm gradient *direction* (not norm) drives it. Auditing all 18 200M checkpoints ([`paper/v0_mechanism_200m.json`](paper/v0_mechanism_200m.json), [`paper/convex_200m.json`](paper/convex_200m.json)) reveals *how*: Layer-0 Roy–Vetterli effective rank tracks loss almost linearly across all 6 gate designs (**`r = -0.964`**; `+30.3%`, `25.71 → 33.49`), while signed `tanh` cuts token anisotropy by **`-33.2%`** (`0.3958 → 0.2642`) and deeper KDA layers dynamically subtract redundant directions (`corr(g_t, cos(v_raw, v0)) = -0.155`). By contrast, RWKV-7 convex `[0,1]` lerp leaves anisotropy unchanged (`0.3983`) and learns *positive* redundancy correlation (`+0.068` on `3/3` seeds).

---

## 5. Exact Fast Decoding (`FastKDADecoder`): 5.14× Faster Batched 16K Serving

In naive PyTorch decoding, compressed-cache attention (MLA) re-expands all `T` past cached tokens every step, slowing down sharply as sequences reach 16K. Normally you can mathematically fold ("absorb") the up-projection matrix into the query—except our models apply RMSNorm *after* up-projecting keys, which breaks standard linear absorption.

We noticed RMSNorm is just a fixed weight vector times **one scalar** per past token and head. Caching that single scalar (`+3.0%` logical cache size) makes absorption **mathematically exact** (`<= 2.77e-5` FP32 logit error, zero retraining), keeps batched (`B=16`) 164M throughput on an RTX 4090 flat from 1K (`2,783 tok/s`) all the way to 16K (**`2,830 tok/s`**, **5.14× faster** than naive eager PyTorch `550 tok/s`, within `0.3%` of Kimi-KDA's `2,839 tok/s`), and actually **cuts real peak GPU VRAM by `25.5%`** (`3,865.8 → 2,881.7 MiB`, saving nearly `1 GiB` by avoiding eager MLA's transient key/value expansion buffers).

*(Honest caveat: at single-request `B=1` 164M 16K, AnchorKDA still trails Kimi-KDA by `6.4%–7.3%`. On Apple M1 MPS, `fused_absorbed` delivers `4.2×–5.8×` speedups at 16K; an earlier 164M 1K MPS median dip (`8.52 tok/s`) had bimodal trials `[8.52, 5.20, 29.12]` from macOS thermal/memory throttling rather than absorption overhead—on RTX 4090 CUDA, 164M 1K speeds up cleanly by `+23.5%`.)*

---

## 6. What Did *Not* Work (And Open Limits)

- **Standardized zero-shot benchmarks ([`paper/zeroshot_eval.json`](paper/zeroshot_eval.json)):** AnchorKDA cuts out-of-distribution WikiText-103 perplexity by **`-5.45%`** (`63.75 → 60.28`, 68M) and **`-5.41%`** (`48.70 → 46.07`, 164M), improves 68M PIQA (`+2.45 pp`, `p=0.0048`) and standard-prompt 2,000-item HellaSwag (`+2.45 pp`, `p=0.0014`) with smaller positive trends at 164M (`+0.60 / +0.95 pp`, `p ≥ 0.21`), and ties statistically on ARC-Easy and near-chance WinoGrande (`p ≥ 0.21`).
- **Exact long-range needle copying (NIAH) & SWLA ([`paper/swla_niah.json`](paper/swla_niah.json)):** Without long-context mid-training, unmodified base checkpoints collapse to `0%` at 8K–16K. Training-free SWLA+Log-N (Liu et al., `arXiv:2610.10114`) rescues NoPE-trained Kimi-KDA from `0.0%` to `5.6%` (68M) and `14.4%` (164M, matching 1K), whereas learned affine Log-N in AnchorKDA can disrupt fixed replacement at 164M (`1K: 14.4% → 1.1%`).
- **Cross-repo Python overlap:** Because we split by `repo_name` without cross-repo deduplication, `32.0%` of `hold200` Python scored-target windows (`0.8%` English) share a 129-token match with the 1.01B training archive. Dropping all overlapping windows preserves every Table 10 ranking and slightly enlarges the signed-vs-baseline gain (`-1.53% → -1.55%`, [`paper/overlap_audit.json`](paper/overlap_audit.json)), and our dedicated `0%`-overlap single-document 16K pool confirms all 16K conclusions cleanly.
- **Distraction / distant-recall probes:** Flipped sign across seeds in the 200M study, so we make no claim of distraction resistance.
- **Open scope:** Scaling past 164M (1.5B tokens) and multi-seed 164M runs remain open.

---

## Where to Go Next

- **Read the full paper:** [paper/anchor_kda.pdf](paper/anchor_kda.pdf)
- **Verify every number in the paper yourself (takes ~5 seconds on CPU):**
  ```bash
  python3 paper/verify_tables.py
  python3 paper/audit_tier_a.py
  ```
- **Try the model or fast decoder in Python:** see the Quick Start in [README.md](README.md) (`anchor_kda.py`, `fast_decode.py`).
