# What AnchorKDA already demonstrates (and what remains open)

21 December 2026 · [Main study](README.md) · [3-min explainer](../EXPLAINER.md) · [Research timeline](../lab/TIMELINE.md) · [Recompute bundled comparisons](kda_evidence.py)

At 200M tokens, the signed model scored better than both the baseline and the detached model on Python and English in all three matched runs. The detached model’s early advantage faded. The study ends before substantial learning-rate decay.

---

## 1. Core matched-initialization finding (68M, 200M tokens)

In the [three-seed matched study](option_b_results.json) (ordinary `β ∈ (0, 1)`, no Log-N, identical shared-weight hashes, sampled batch streams, and LR schedules), equal-weight Python/English 1K loss moved from `1.01156` (baseline) to **`0.99609` bpb** (signed `tanh`, `−0.01548` bpb, `−1.53%`).

The [continuation design](CONTINUATION_200M.md) specified Signed minus baseline as the primary endpoint and Signed minus Detached as the main mechanism comparison. The first two seeds were specified before continuation. Seed 2026 was added later. Below, negative values favor Signed in bits per byte.

| Seed | Python vs. baseline | English vs. baseline | Python vs. Detached | English vs. Detached |
|---|---:|---:|---:|---:|
| 42 | -0.016214 | -0.014336 | -0.017283 | -0.015653 |
| 137 | -0.016384 | -0.012633 | -0.016574 | -0.013545 |
| 2026 | -0.019648 | -0.013652 | -0.020885 | -0.016373 |

- **Detached trajectory.** Blocking only the direct gradient through `v_0` (`stopgrad`) leaves the forward equation and gate learning intact. Detached reuse helps earlier in training and then fades, ending at `1.01281` bpb (`+0.00124` vs. baseline; slightly worse on `3/3` seeds). See the [per-window trajectories](trajectory.json) and run `python3 paper/trajectory.py --verify` to recompute both panels of Figure 1.
- **Learning-rate schedule.** Every matched 200M arm runs only the first **`6,103 / 30,517` updates** of a 1B-token cosine schedule, ending at **`91.84%` of peak LR**. This measures the advantage in an early high-LR phase; persistence after full LR cooldown is untested.
- **Gate controls and gradient interventions.** Static signed (`1.00200`), [RWKV-7-style convex `[0, 1]`](convex_200m.json) (`1.00095`, changing initialization to `5%` reuse and raw-value shrinkage), and nonnegative `half_tanh` (`1.00005`) recover `61.8%`, `68.6%`, and `74.4%` of the signed gain. Short 5M-token optimizer-matched [branch switches](continuation_results.json) (`153` updates at 40M and 195M) favor restoring activation-gradient direction over amplifying ordinary magnitude alone (activation norm matching occurs per microbatch before Muon orthogonalization and 4-microbatch accumulation).
- **Uncertainty and overlap.** The 95% block bootstrap CI for signed minus baseline is `[−0.01649, −0.01450]` bpb conditional on these three seeds (two-sided sign test over 3 seeds gives `p = 0.25`). Under the exhaustive stride-1 exact 129-token check against the 1.01B-token reference archive (`968125289c2a`, [exact overlap audit](overlap_audit_exact.json), [filtered metrics](../output/audit-6533737/filtered.json)), the reduction is `1.530%` original, `1.557%` excluding archive target hits (`87` Python, `2` English), `1.563%` excluding archive full-window hits (`119` Python, `5` English), and `1.535%` excluding each seed's replayed sampled target hits (`41 / 45 / 42` Python, `1` English). Exact 129-token screens do not rule out shorter or semantic matches.

---

## 2. What survives at 16K context (and exact retrieval)?

- **Fixed Log-N narrows raw gaps:** Applying common fixed inference-time Log-N ([2×2 factorial](factorial_2x2_200m.json)) explains most of the raw 16K advantage of bundled checkpoints and outperforms learned slopes on 164M code.
- **Strictly validation-only 16K pool ([`clean_validation_16k.json`](clean_validation_16k.json)):** On `n = 18` Python and `n = 7` English single documents with zero EOT tokens and zero exact 129-token hits in the 1.01B-token reference archive (`pool_sha256` `22ed08f0e128`), paired with a matched-short foreign-prefix control (final `1,025` tokens preserved, averaging three cyclically assigned donors), 200M signed-only beats baseline under common fixed Log-N by **`−0.03438` bpb** `[−0.04851, −0.02139]` on Python (`16/18` docs, `3/3` seeds) and **`−0.02518` bpb** `[−0.04164, −0.00953]` on English (`6/7` docs).
- **Effect of the real prefix.** Decomposing `Δ_16K = Δ_1K + Δ_(Fgn−1K) + Δ_(Real−Fgn)` yields `−0.01702 − 0.01972 + 0.00236 = −0.03438` (Python) and `−0.02248 − 0.01973 + 0.01704 ≈ −0.02518` (English). Under this foreign-prefix intervention, signed reuse has better 1K modeling and a smaller penalty from unrelated distant context, with **no consistent evidence of extracting extra `>1K` semantic information** beyond baseline.
- **Scope limits:** Only `7` strict validation English documents survive; donors are reused across comparisons; no `16K − 1K` 95% CI is strictly below zero in any of 40 cells; the 1.01B-token reference archive cannot certify the 1.515B-token 164M pool; the 164M fixed-Log-N Python interval crosses zero (`−0.01586`, `[−0.03348, +0.00211]`); and an earlier 64-document distraction check flipped sign across seeds.
- **Exact retrieval negative result ([`swla_niah.json`](swla_niah.json), [`swla_niah_200m_signed.json`](swla_niah_200m_signed.json)):** At 16K the native 68M bundle scores 3/90 and its baseline scores 0/90. In the 200M matched study under SWLA with fixed scaling, baseline scores 0, 0 and 5 hits per 90 prompts. Signed scores zero on every seed. Adding training-free SWLA zero-state resets on top of fixed Log-N consistently worsens 200M signed-only target NLL across all three seeds at 4K and 16K. Comparing Signed with baseline under the same SWLA rule at 16K gives NLL differences of `+2.825`, `+0.085` and `+2.567` nats.

---

## 3. Longer bundled runs & external benchmarks

The older complete recipe bundles signed `v_0`, learned Log-N, and `β ∈ (0, 2)` across five training pairs (repeated horizons on related data, not 35 independent replications; matched token budgets and seeds within pairs, without guaranteed identical shared-weight initialization; not a scaling law):

| Training pair (bundled recipe) | Tokens / model | Lower loss | 16K code loss reduction | Training speed change |
|---|---:|---:|---:|---:|
| 20M Muon | 300M | 7/7 | 16.4% | +0.6% |
| 68M Muon, seed 42 | 1B | 7/7 | 13.4% | −0.5% |
| 68M Muon, seed 137 | 1B | 7/7 | 10.5% | −1.2% |
| 164M Muon | 1.5B | 7/7 | 7.4% | −0.3% |
| 68M AdamW | 80M | 7/7 | 7.6% | +8.3% |

Source logs: [Stage 3](../rung2_gpu/stage3_chinchilla_results.json) and [Stage 4](../rung2_gpu/stage4_scaling_results.json) (RTX 4090, `≥ 262,144` tokens per horizon). Averaging both 68M 1B seeds gives `−1.3%` Code 1K, `−12.0%` Code 16K, `−1.0%` English 1K, and `−2.3%` English 8K — relative next-token loss reductions, not coding tasks solved.

On the [full 5,153-item LAMBADA-OpenAI test split](tier_a_results.json), these bundled checkpoints gain `+149` (68M) and `+155` (164M) exact final words, of which **`+145` (97.3%) and `+151` (97.4%) are repeated words already appearing in the prompt** (`+4` unseen words at each scale; [subgroup breakdown](preflight_slices.json)). Because those checkpoints use the bundled, init-shifted recipe, the LAMBADA gain cannot be attributed solely to signed `v_0` reuse. HellaSwag uses a custom prompt and mixed raw accuracy; ARC-Easy and WinoGrande point estimates are negative/inconclusive ([external benchmarks](zeroshot_eval.json)).

---

## 4. Practical training cost & revised L4 decode benchmark

- **Training cost (no repeatable saving established):** At 68M and 1B tokens, mean training speed moved from `99,914` to `99,033` tok/s (`−0.88%`), peak GPU memory from `9.76` to `9.77 GiB`, and recorded training-only cost from `$2.47` to `$2.50`. Both models use `48.64 MiB` of estimated logical state at 16K (the memory advantage belongs to the 3:1 hybrid backbone, not `v_0`). Comparing AnchorKDA at `900M` tokens against KDA at `1B` on the 16-batch 1K curve beats both final KDA losses on seed `42` (`−9.5%` cost) but misses code by `+0.0021` bpb on seed `137` (`−8.9%` cost). **No repeatable cost-to-target saving is established.**
- **Revised NVIDIA L4 `bf16` decode benchmark ([`decode_bench_cuda_v2.json`](decode_bench_cuda_v2.json)):** Replacing the withdrawn RTX 4090 peak-memory numbers ([`decode_bench_cuda.json`](decode_bench_cuda.json), where eager retained a redundant `~789 MiB` cache), the revised benchmark frees staging caches before timing, separates conversion from steady-decode peaks, and checks timed `bf16` outputs. At `B = 16` and `16K`, `fused_absorbed` cuts unconfounded steady-decode peak allocated VRAM by **63.2%** at 68M (`1,702.2 → 626.8 MiB`) and **56.2%** at 164M (`3,071.1 → 1,343.8 MiB`) while accelerating AnchorKDA by **3.13×** (`308.0 → 963.2 tok/s`) and **4.69×** (`154.4 → 724.7 tok/s`).
- **Decode caveats:** (1) Speedup is shared by both KDA models and optimized baseline stays faster (`1,022.4` / `764.8 tok/s`); (2) caches are synthetic tiled 1K prefills, excluding real 16K prefill cost; (3) timed `bf16` validation uses random tokens (`95.4%` absorbed greedy argmax agreement with eager across `3,200` rows; natural-text `bf16` parity untested); (4) holding both parent and fused weights adds `+58.2` / `+170.9 MiB`, so `164M B = 1 16K` increases steady allocated VRAM by `+10.6%` (`497.1 → 549.7 MiB`); and (5) unchunked one-time `cache_conversion` produces a higher transient `synthetic_run` peak (`1,515.5` / `2,875.5 MiB`).

---

## 5. Historical audit status (`output/audit-6533737`)

| Status | Summary against commit `6533737` ([audit](../output/audit-6533737/README.md), [replay](../output/revision-b028f95/README.md)) |
|---|---|
| **Resolved** | Exhaustive stride-1 exact 129-token overlap scan & sampled-batch replay; FP16 RMSNorm and CPU GDN numerical fixes + tests; strictly validation-only 16K pool + matched-short 3-donor foreign-prefix control; 3-seed 200M signed-only SWLA NIAH negative check; unconfounded L4 `bf16` decode benchmark (with legacy RTX 4090 peak memory withdrawn); reversed factorial CIs, convex step-zero disclosure, within-head centered gate correlation, truncated 1B LR schedule disclosure, detached early-help/fade framing, and ~97% repeated-word LAMBADA breakdown. |
| **Outstanding** | Full LR cooldown for matched 200M arms; external raw data/weights and `B13`/`B16` weights unavailable locally; 164M 1.515B-token overlap coverage and shorter/semantic matching; strict English `n = 7` and donor reuse; natural-text `bf16` absorbed-decode parity and real 16K prefill; repeatable training-dollar savings, exact retrieval recovery, and downstream software-task gains. |

---

## 6. What would test the remaining claims?

Keep signed reuse as the candidate and unmodified KDA as the control under a complete LR cooldown, identical hardware, and common fixed inference scaling. Pre-specify a quality threshold before training and count wall-clock time, GPU memory, failures, and dollars to reach it. Evaluate on non-saturated tasks requiring cross-file dependencies before making economic or software-engineering claims.
