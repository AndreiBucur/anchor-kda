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

We trained matched models at **20M** (300M tokens), **68M** (1B tokens, two seeds + Qwen-GDN transfer + Transformer++ NoPE), and **164M** (1.5B tokens), plus a plain-AdamW check.

![Three-Scale Training Study](paper/figures/fig1_scaling_law.png)
*Lower `bpb` (bits per byte) = better language modeling; higher LAMBADA % = better final-word prediction.*

- **Consistent language-modeling gains:** AnchorKDA beat our local Kimi-KDA baseline across all 28 Muon comparisons (20M–164M), all 7 plain-AdamW horizons, and transferred cleanly to local Qwen-GDN (`-0.1215 bpb` at 16K code) with `<0.07%` extra parameters and `<1%` training speed difference.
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
- **Takeaway:** Long-context hybrid papers should always compare against a common fixed-temperature baseline on identical targets so runtime temperature scaling isn't mistaken for a training breakthrough.

### Surprise #2: Why the `v0` shortcut actually works (3-seed matched-init proof)

To isolate `v0` completely (turning Log-N and `beta in (0,2)` **off**), we trained 5 matched 68M variants across **3 random seeds** for 200M tokens starting from **cryptographically identical initial weights and identical training batches**:

| Variant (68M, 200M tokens, 3-seed mean) | 1K Loss (`bpb` ↓) | Share of Gain | Plain-English Lesson |
|---|---:|---:|---|
| Baseline KDA (no `v0`) | `1.01156` | `0%` | Reference |
| **Detached (`stopgrad` on `v0`)** | `1.01281` | **`-8.0%`** | Same forward shortcut, only blocks backward gradient to Layer 0 → **wipes out 100% of the gain (3/3 seeds)** |
| Static signed scalar (`tanh(b)`) | `1.00200` | `61.8%` | One constant per head already captures ~62% of the win |
| Positive-only (`max(0, tanh)`) | `1.00005` | `74.4%` | Loses to signed `tanh` on 3/3 seeds (ReLU also loses at 40M) |
| **Signed dynamic (`tanh`)** | **`0.99609`** | **`100%`** | **-1.53% loss (3/3 seeds); learns 59–71% negative gates** |

Two real scientific takeaways jump out of this table:
1. **Negative gates matter in KDA—opposite of standard Transformers.** In standard softmax Transformers (SATFormer, TMLR 2026), positive-only ReLU gates beat signed `tanh`. In KDA linear-attention layers, **negative gates account for 25.6% of the total gain**, beating both `max(0, tanh)` and ReLU.
2. **Gradient *direction* drives the gain.** Blocking only the backward gradient through `v0` destroys the entire benefit on all 3 seeds. Short 5M-token branch switches from identical optimizer states confirm that restoring the **gradient direction** (at normal magnitude) recovers the gain, while merely boosting gradient magnitude fails.

---

## 5. Exact Fast Decoding (`FastKDADecoder`): 5.14× Faster Batched 16K Serving

In naive PyTorch decoding, compressed-cache attention (MLA) re-expands all `T` past cached tokens every step, slowing down sharply as sequences reach 16K. Normally you can mathematically fold ("absorb") the up-projection matrix into the query—except our models apply RMSNorm *after* up-projecting keys, which breaks standard linear absorption.

We noticed RMSNorm is just a fixed weight vector times **one scalar** per past token and head. Caching that single scalar (`+3.0%` active cache memory) makes absorption **mathematically exact** (`<= 2.77e-5` FP32 logit error, zero retraining) and keeps batched (`B=16`) 164M throughput on an RTX 4090 flat from 1K (`2,783 tok/s`) all the way to 16K (**`2,830 tok/s`**, **5.14× faster** than naive eager PyTorch `550 tok/s`, and within `0.3%` of Kimi-KDA's `2,839 tok/s`).

*(Honest caveat: at single-request `B=1` 164M 16K, AnchorKDA still trails Kimi-KDA by `6.4%–7.3%`, and on Apple M1 MPS at short 1K context, absorption adds overhead at 164M before delivering `4.2×–5.8×` speedups at 16K.)*

---

## 6. What Did *Not* Work (And Open Limits)

- **HellaSwag (500 items):** Effectively tied across all scales (differences smaller than the ~2.1% standard error).
- **Exact long-range needle copying (NIAH):** Near 0% exact greedy match past 1K on most base checkpoints without long-context mid-training.
- **Distraction / distant-recall probes:** Flipped sign across seeds in the 200M study, so we make no claim of distraction resistance.
- **Open scope:** Scaling past 164M (1.5B tokens), multi-seed 164M runs, standalone Log-N-only training runs, and RoPE/YaRN Transformer baselines remain open.

---

## Where to Go Next

- **Read the full paper:** [paper/anchor_kda.pdf](paper/anchor_kda.pdf)
- **Verify every number in the paper yourself (takes ~5 seconds on CPU):**
  ```bash
  python3 paper/verify_tables.py
  python3 paper/audit_tier_a.py
  ```
- **Try the model or fast decoder in Python:** see the Quick Start in [README.md](README.md) (`anchor_kda.py`, `fast_decode.py`).
