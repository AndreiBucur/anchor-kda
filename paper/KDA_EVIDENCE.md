# What AnchorKDA Demonstrates — and What Remains Open

21 December 2026 · [Reviewer guide & reproduction](README.md) · [Paper PDF](anchor_kda.pdf) · [3-min explainer](../EXPLAINER.md) · [Research timeline](../lab/TIMELINE.md) · [Recompute bundled tables](kda_evidence.py)

**On this page:** [1. Core matched study](#1-core-matched-study-68m-200m-tokens) · [2. 16K context & retrieval](#2-long-context-prediction-16k-and-exact-retrieval) · [3. Earlier bundled runs](#3-earlier-bundled-runs-and-external-benchmarks) · [4. Cost & L4 decode](#4-training-cost-and-revised-l4-decode-benchmark) · [5. Audit vs. revision](#5-original-historical-audit-vs-revised-findings) · [6. Next decisive test](#6-what-would-test-the-remaining-claims)

**Bottom line:** In the matched 68M, 200M-token study, signed value reuse beats both the ungated baseline and the detached-gradient control on Python and English across all three seeds, while detached reuse's early advantage fades. The study stops before learning-rate decay (`91.84%` of peak LR), and does not establish persistence after cooldown, distant semantic extraction, exact retrieval, or repeatable training-cost savings.

---

## 1. Core matched study (68M, 200M tokens)

In the [three-seed matched study](option_b_results.json) (ordinary `β ∈ (0, 1)`, no Log-N, identical shared-weight hashes, batch streams, and LR schedules), equal-weight Python/English 1K loss drops from `1.01156` (baseline) to **`0.99609` bpb** with signed `tanh` reuse (`−0.01548` bpb, `−1.53%`).

The [continuation protocol](CONTINUATION_200M.md) specified Signed minus baseline as the primary endpoint and Signed minus Detached as the main mechanism comparison. Seeds `42` and `137` were specified before continuation; seed `2026` was added later. Negative values below favor Signed (bpb):

| Seed | Python vs. baseline | English vs. baseline | Python vs. Detached | English vs. Detached |
|---|---:|---:|---:|---:|
| 42 | −0.016214 | −0.014336 | −0.017283 | −0.015653 |
| 137 | −0.016384 | −0.012633 | −0.016574 | −0.013545 |
| 2026 | −0.019648 | −0.013652 | −0.020885 | −0.016373 |

### Trajectory, schedule, and mechanism controls

- **Detached trajectory:** Blocking only the direct gradient through copied `v_0` (`stopgrad`) leaves the forward equation and gate learning intact. Detached reuse beats baseline early (`−0.00534` bpb at 40M, `−0.00167` at 120M) and then fades, ending at `1.01281` bpb (`+0.00124` vs. baseline on the original panel; `+0.00025` with mixed seed signs after full-window overlap filtering). Recompute both panels of Figure 1 from [`trajectory.json`](trajectory.json) with `python3 paper/trajectory.py --verify`.
- **Truncated LR schedule (key caveat):** Every 200M arm runs only the first **`6,103 / 30,517` steps** of a 1B-token cosine schedule, stopping at **`91.84%` of peak LR**. This measures an early high-LR regime; behavior after full LR cooldown is untested.
- **Gate-form controls:** Static signed (`1.00200`), [RWKV-7 convex `[0, 1]`](convex_200m.json) (`1.00095`, which also changes initialization to `5%` reuse and shrinks raw values), and nonnegative `half_tanh` (`1.00005`) recover `61.8%`, `68.6%`, and `74.4%` of the signed gain. These favor signed `tanh` among tested variants without isolating sign as the sole cause.
- **Short backward-rule branches:** Over 5M-token (`153`-update) optimizer-matched [branches](continuation_results.json) from 40M and 195M (seeds `42` and `137`), restoring activation-gradient direction beats amplifying ordinary norm alone. Activation norm matching occurs per microbatch before Muon orthogonalization and 4-microbatch accumulation, so parameter-update norms and directions remain unconstrained.

### Overlap sensitivity and uncertainty

- **Sampling uncertainty:** Conditional on these three seeds, the 95% paired block-bootstrap CI for Signed minus baseline is `[−0.01649, −0.01450]` bpb. Across only 3 seeds, a two-sided sign test gives `p = 0.25`; window CIs do not establish precision over new training seeds.
- **Exhaustive 129-token overlap screen:** Using the stride-1 exact scan against the 1.01B-token reference archive (`968125289c2a`, [`overlap_audit_exact.json`](overlap_audit_exact.json), [`filtered.json`](../output/audit-6533737/filtered.json)):

| 1K evaluation mask | Signed reduction vs. baseline | Excluded exact 129-token matches |
|---|---:|---|
| Original 512 windows | `1.530%` | None |
| Exclude archive target hits | `1.557%` | `87` Python, `2` English |
| Exclude archive full-window hits | `1.563%` | `119` Python, `5` English |
| Exclude per-seed replayed sampled target hits | `1.535%` | `41 / 45 / 42` Python, `1` English per seed |

Exact 129-token checks do not rule out shorter or semantic overlap.

### Representation probes (exploratory)

In the [original geometry probe](v0_mechanism_200m.json) and the audit's [head-centered reanalysis](../output/audit-6533737/heads.json), subtracting head means reduces signed gate–alignment correlation from `−0.1552` to `−0.0517`. Effective-rank correlation with loss (`−0.964` across 6 arm means; `−0.390` after subtracting arm means) is purely descriptive and does not establish cancellation or rank as causal mechanisms.

---

## 2. Long-context prediction (16K) and exact retrieval

### Scaling sensitivity and strict validation-only 16K pool

Applying common fixed inference-time Log-N ([2×2 factorial](factorial_2x2_200m.json)) accounts for most of the raw 16K gap of bundled checkpoints and outperforms learned slopes on 164M code.

To separate short-context accuracy from distant context without archive matches or supplemental split ambiguity, [`clean_validation_16k.json`](clean_validation_16k.json) evaluates single validation documents (`pool_sha256` `22ed08f0e128`, zero EOT tokens, zero exact 129-token hits in the 1.01B-token reference archive) with a matched-short foreign-prefix control (final `1,025` tokens intact, averaging three cyclic donors). Decomposing `Δ_16K = Δ_1K + Δ_(Fgn−1K) + Δ_(Real−Fgn)` for 200M signed-only minus baseline under common fixed Log-N (bpb; negative favors Signed):

| Domain | Docs (`n`) | `Δ_1K` | `Δ_(Fgn−1K)` | `Δ_(Real−Fgn)` | `Δ_16K` `[95% CI]` | Doc / seed wins |
|---|---:|---:|---:|---:|---:|---|
| Python | 18 | −0.01702 | −0.01972 | +0.00236 | **−0.03438** `[−0.04851, −0.02139]` | `16/18` docs, `3/3` seeds |
| English | 7 | −0.02248 | −0.01973 | +0.01704 | **−0.02518** `[−0.04164, −0.00953]` | `6/7` docs (seed `42` CI crosses `0`) |

*(English components sum to `−0.02517` vs. `−0.02518` due to rounding.)*

- **Interpretation:** Signed reuse shows lower 1K loss and a smaller penalty under unrelated foreign prefixes, with **no consistent evidence of extracting extra `>1K` semantic information** beyond baseline.
- **Scope limits:**
  - Only `7` strict validation English documents survive, and donors are reused cyclically across comparisons.
  - No `16K − 1K` 95% CI is strictly below zero across any of the 40 tested cells.
  - The 1.01B-token archive cannot audit the separate 1.515B-token 164M pool, and the 164M fixed-Log-N Python CI crosses zero (`−0.01586`, `[−0.03348, +0.00211]`).
  - An earlier 64-document 4K distraction check flipped sign across seeds in both domains.

### Exact retrieval negative result

- **Matched 200M signed-only ([`swla_niah_200m_signed.json`](swla_niah_200m_signed.json)):** At 16K under SWLA + fixed Log-N, baseline gets `0`, `0`, and `5` exact hits per 90 prompts (seeds `42 / 137 / 2026`); Signed gets **`0` on every seed**. Signed minus baseline target NLL is `+2.825`, `+0.085`, and `+2.567` nats. Adding training-free SWLA zero-state resets on top of fixed Log-N worsens 200M signed-only NLL across `3/3` seeds at both 4K and 16K.
- **Older bundled 68M checkpoint ([`swla_niah.json`](swla_niah.json)):** Native 16K retrieval is also near floor (`3/90` vs. baseline `0/90`).

---

## 3. Earlier bundled runs and external benchmarks

Earlier multi-scale runs combine **three changes together** (signed `v_0`, learned Log-N, and `β ∈ (0, 2)`) without guaranteed identical shared-weight initialization. They cannot isolate signed `v_0` reuse, repeated horizons on related data are not 35 independent replications, and one budget per scale is not a scaling law.

| Training pair (bundled recipe) | Tokens / model | Lower loss | 16K code loss reduction | Training speed change |
|---|---:|---:|---:|---:|
| 20M Muon | 300M | 7/7 | 16.4% | +0.6% |
| 68M Muon, seed 42 | 1B | 7/7 | 13.4% | −0.5% |
| 68M Muon, seed 137 | 1B | 7/7 | 10.5% | −1.2% |
| 164M Muon | 1.5B | 7/7 | 7.4% | −0.3% |
| 68M AdamW | 80M | 7/7 | 7.6% | +8.3% |

Source logs: [Stage 3](../rung2_gpu/stage3_chinchilla_results.json) and [Stage 4](../rung2_gpu/stage4_scaling_results.json) (RTX 4090, `≥ 262,144` tokens per horizon). Across both 68M 1B seeds, mean reductions are `−1.3%` (Code 1K), `−12.0%` (Code 16K), `−1.0%` (English 1K), and `−2.3%` (English 8K) — relative next-token loss reductions, not coding tasks solved.

**External zero-shot benchmarks (bundled checkpoints only):**
- **LAMBADA-OpenAI (5,153 items, [`tier_a_results.json`](tier_a_results.json), [`preflight_slices.json`](preflight_slices.json)):** Net gains are `+149` (68M) and `+155` (164M) exact final words, of which **`+145` (97.3%) and `+151` (97.4%) are repeated words already in the prompt** (`+4` unseen words at each scale). Because these checkpoints use the init-shifted bundle, gains cannot be attributed solely to signed `v_0`.
- **Other zero-shot tasks ([`zeroshot_eval.json`](zeroshot_eval.json)):** HellaSwag uses a custom prompt and shows mixed raw accuracy; ARC-Easy and WinoGrande point estimates are negative or inconclusive.

---

## 4. Training cost and revised L4 decode benchmark

### Training cost (no repeatable saving established)

- **68M at 1B tokens:** Mean training speed moved from `99,914` to `99,033` tok/s (`−0.88%`), peak GPU memory from `9.76` to `9.77 GiB`, and recorded training-only cost from `$2.47` to `$2.50`.
- **Logical state size:** Both models use `48.64 MiB` of estimated logical state at 16K (the state saving comes from the 3:1 hybrid backbone, not `v_0`).
- **Cost-to-target check (`900M` AnchorKDA vs. `1B` KDA on the 16-batch 1K curve):** Beats both final baseline losses on seed `42` (`−9.5%` cost) but misses code by `+0.0021` bpb on seed `137` (`−8.9%` cost). **No repeatable cost-to-target saving is established.**

### Revised NVIDIA L4 `bf16` decode benchmark ([`decode_bench_cuda_v2.json`](decode_bench_cuda_v2.json))

This run **replaces the withdrawn RTX 4090 peak-memory comparison** ([`decode_bench_cuda.json`](decode_bench_cuda.json), where eager retained a redundant `~789 MiB` cache and counted setup in peaks). The revised harness frees staging caches before timing, separates conversion from steady-decode peaks, and checks timed `bf16` outputs.

At `B = 16` and `16K` (`eager → fused_absorbed`):

| AnchorKDA scale | Steady peak VRAM | AnchorKDA throughput | Optimized baseline throughput |
|---|---:|---:|---:|
| 68M | `1,702.2 → 626.8 MiB` (**−63.2%**) | `308.0 → 963.2 tok/s` (**3.13×**) | `1,022.4 tok/s` (faster) |
| 164M | `3,071.1 → 1,343.8 MiB` (**−56.2%**) | `154.4 → 724.7 tok/s` (**4.69×**) | `764.8 tok/s` (faster) |

**Decode caveats:**
- **Shared optimization:** Both KDA models benefit from absorbed MLA decoding, and the optimized baseline remains faster at both scales.
- **Synthetic prefill:** Caches tile a 1K prefill state and exclude real 16K prefill latency.
- **Timed `bf16` parity check:** Uses random tokens (`95.4%` absorbed greedy argmax match with eager across `3,200` rows); natural-text `bf16` parity is untested.
- **Weight duplication at small batch:** Retaining both parent and fused weights adds `+58.2` / `+170.9 MiB`, so `164M B = 1, 16K` increases steady allocated VRAM by `+10.6%` (`497.1 → 549.7 MiB`).
- **Transient conversion peak:** Unchunked one-time `cache_conversion` produces a higher `synthetic_run` peak (`1,515.5` / `2,875.5 MiB`).

---

## 5. Original historical audit vs. revised findings

- **Original historical audit ([`output/audit-6533737`](../output/audit-6533737/README.md), commit `6533737`):** Preserved intact as the pre-revision record. It confirmed the core 68M 200M-token matched loss reduction survived exact overlap auditing, while identifying incomplete strided overlap screening, FP16 RMSNorm and CPU scalar GDN bugs, confounded RTX 4090 peak-memory comparisons, and overstated mechanism, 16K, and LAMBADA claims.
- **Resolved in the current revision ([`output/revision-b028f95`](../output/revision-b028f95/README.md) + revised paper & benchmarks):**
  - Exhaustive stride-1 exact 129-token overlap scan and per-seed sampled-batch replay.
  - FP16 RMSNorm and CPU GDN numerical fixes, regression tests, and post-fix CPU/MPS replay.
  - Strictly validation-only 16K pool with matched-short 3-donor foreign-prefix control.
  - 3-seed 200M signed-only SWLA NIAH negative check.
  - Unconfounded L4 `bf16` decode benchmark (legacy RTX 4090 peak memory withdrawn).
  - Manuscript and Figure 1 (`trajectory.py`) updates: fixed reversed factorial CIs, disclosed convex `5%` init, within-head centered gate correlations, truncated 1B LR schedule (`91.84%` peak), detached early-help/fade trajectory framing, and `~97%` repeated-word LAMBADA breakdown.
- **Still open (unresolved):**
  - Full LR cooldown for matched 200M arms.
  - External raw training data/weights and locally unavailable `B13` / `B16` weights.
  - 164M `1.515B`-token overlap coverage plus shorter-than-129-token and semantic matching.
  - Strict validation English sample size (`n = 7`) and cyclic donor reuse.
  - Natural-text `bf16` absorbed-decode parity and real 16K prefill latency.
  - Repeatable training-dollar savings, exact retrieval recovery, and downstream software-task gains.

---

## 6. What would test the remaining claims?

Keep signed reuse as the candidate and unmodified KDA as the control under a complete LR cooldown, identical hardware, and common fixed inference scaling. Pre-specify a quality threshold before training and count wall-clock time, GPU memory, failures, and dollars to reach it. Evaluate on non-saturated tasks requiring cross-file dependencies before making economic or software-engineering claims.
