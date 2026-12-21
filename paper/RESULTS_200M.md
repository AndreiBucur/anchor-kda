# Gradient direction helped at both 40M and 195M tokens

> **Current interpretation (21 Dec 2026)** — [Figure 1](figures/trajectory.png) and the [per-window measurements](trajectory.json) show a temporary advantage for detached reuse. Its mean difference from baseline moves from −0.00534 to −0.00167 to +0.00124 bpb at 40M, 120M and 200M tokens. The 200M result uses 6,103 of 30,517 steps and ends at 91.84% of peak learning rate. The effect after cooldown remains unknown. Earlier table and section numbers below refer to past drafts.
>
> **Update (15 Dec 2026):** Extended to a 3rd independent seed (`2026`) plus matched non-negative `half_tanh` (200M, all 3 seeds) and unbounded ReLU (40M, seeds 42 & 137) controls in [`option_b_results.json`](option_b_results.json) and §8 of [`anchor_kda.pdf`](anchor_kda.pdf) (`1.01156 → 0.99609` bpb, `-1.53%`, `3/3` seeds).
>
> **Update (18–19 Dec 2026):** Stride-64 overlap auditing ([`overlap_audit.json`](overlap_audit.json)) confirmed every Table 10 ranking on its filtered `hold200` targets (`-1.55%`, `3/3` CIs excluding zero). Adding three matched RWKV-7 convex `[0,1]` lerp runs (`C01–C03`, [`convex_200m.json`](convex_200m.json), `4/4` exact SHA-256 parity) yielded `1.00095` mean (`68.6%` share; signed `tanh` wins `3/3` seeds by `-0.00486` bpb), and auditing all 18 checkpoints ([`v0_mechanism_200m.json`](v0_mechanism_200m.json), Figure 6) showed Layer-0 effective rank tracks loss across the six arm means (`r = -0.964`; `+30.3%` for signed `tanh`, whereas RWKV-7 convex leaves anisotropy unchanged at `0.3983` and learns positive pooled `corr(g_t, cos) = +0.068`). A complete **3-seed 2×2 factorial** (`12` checkpoints `B01–B06, B13–B18`, [`factorial_2x2_200m.json`](factorial_2x2_200m.json)) separated $v_0$ (`94.3%` of 1K gain) from learned Log-$N$ (`7.9%`) across all three seeds without $\beta \in (0,2)$.
>
> **Audit correction (20 Dec 2026):** An exhaustive stride-1 scan ([`overlap_audit_exact.json`](overlap_audit_exact.json), [`output/audit-6533737/README.md`](../output/audit-6533737/README.md)) found 87 Python and 2 English target-window matches (119 and 5 full-window matches) against the 1.01B-token reference archive; excluding them gives `-1.557%` (target) and `-1.563%` (full window), and excluding each seed's replayed sampled-batch matches gives `-1.535%`. Effective-rank correlation is `-0.964` across 6 arm means, `-0.932` across 18 checkpoints, and `-0.390` within arms; subtracting head means reduces signed `corr(g_t, cos)` from `-0.1552` to `-0.0517` (exploratory association only). The original 2-seed study record and 16 branch switches are preserved verbatim below.

On two 68M KDA hybrid seeds, the model with a dynamic signed gate beat the matched baseline at 200M. Blocking the direct gradient through the reused first-layer value eliminated the average advantage. The short interventions support a narrower explanation. Changing the gradient's direction at fixed activation-gradient norm improved loss at both training ages. Increasing its norm while preserving the original direction did not reproduce that gain.

## Primary endpoint

The [design](CONTINUATION_200M.md) specified equal weights for Python and English. Each domain contributed 256 new 1K windows with 512 scored targets each. Values are bits per byte, lower is better. The new evaluation pool was built after verifying and excluding the pilot's validation groups. Prior 40M scores from the original pilot used other examples.

| Arm | Seed 42 | Seed 137 | Mean |
|---|---:|---:|---:|
| Baseline KDA | 1.01069 | 1.01185 | 1.01127 |
| Signed dynamic | **0.99541** | **0.99734** | **0.99638** |
| Static signed | 1.00208 | 1.00224 | 1.00216 |
| Signed dynamic with detached value | 1.01188 | 1.01240 | 1.01214 |

Signed minus baseline was −0.01528 and −0.01451 bpb. Approximate 95% block bootstrap intervals were [−0.01692, −0.01367] and [−0.01621, −0.01282]. The mean reduction was 1.47% relative to baseline loss. Both domains improved on both seeds. The static arm captured about 56% and 66% of the gain. Its gap to dynamic gating narrowed from 40M to 200M. The detached arm was near baseline at 200M. The earlier estimate that detachment removed 70–74% of the gain applies to the pilot endpoint only.

## Short interventions with matched optimizer state

At each age, copies of the saved models ran another 153 updates (5,013,504 tokens) on the same batches and learning-rate schedule as their untreated controls. The following entries are changes in bpb compared with continuing the same checkpoint normally. Negative values favor the intervention. The switch-off arm starts from a signed model. The other three start from a detached model.

| Change to the direct gradient | 40M, seed 42 | 40M, seed 137 | 195M, seed 42 | 195M, seed 137 |
|---|---:|---:|---:|---:|
| Block it | +0.002792 | +0.001874 | +0.000669 | +0.000916 |
| Restore it | −0.002206 | −0.002712 | −0.001847 | −0.001028 |
| Restore direction, retain ordinary norm | −0.002497 | −0.002953 | −0.001899 | −0.001235 |
| Restore norm, retain ordinary direction | +0.000481 | +0.000376 | +0.000284 | +0.000074 |

The direction-only intervention beat the magnitude-only intervention by 0.00131–0.00333 bpb across the four comparisons. Within-checkpoint intervals for those paired contrasts excluded zero. Direction-only and full restoration were much closer. Three of four paired intervals for their difference included zero. There is insufficient evidence to prefer normalization to ordinary signed training.

Norm matching happens at the first KDA value activation within each microbatch, before optimizer transformations. The gradient direction control does not fix the eventual parameter-update norm. None of the 16 short interventions triggered global gradient clipping. Prior optimizer history remains specific to the source trajectory. These experiments show local effects over 5M tokens. A long-run training advantage from enforcing either artificial rule remains untested.

## Does relevant history explain the advantage?

The signed-minus-baseline change in the unrelated-prefix penalty, adjusted for position scaling, was +0.00180 and −0.00242 bpb on Python, and −0.00523 and +0.00058 on English. The direction varied with the seed in both domains. On 1,079 distant-only Python token occurrences, the change in benefit from real history was +0.0857 and −0.0788 nats. For the 2,397 English occurrences it was −0.0764 and −0.0297 nats. These contrasts do not support general claims of stronger retrieval or distraction resistance. An earlier pilot suggested the latter.

## Interpretation for the paper

The strongest result is that routing the training gradient matters even late in this 200M schedule. [SATFormer](https://arxiv.org/pdf/2605.03953) already describes the direct gradient in gated value reuse. Our evidence concerns interventions on that gradient in this KDA hybrid. The experiment leaves open whether the forward gate must be signed. Both optional nonnegative gate pairs were skipped when the remaining safe runtime was too short. The most useful next comparison is the matched positive half of tanh against signed tanh, with a third seed for the main and direction controls before making broad claims.

Only two seeds were trained. All scores use CUDA BF16, a single local implementation and one optimizer recipe. The 10,000 paired bootstrap draws resample blocks of eight packed windows by domain or whole groups of four donor documents. They estimate data sensitivity conditional on each checkpoint, exclude training-seed uncertainty and have no multiplicity correction. This is a research continuation, with a separate final evaluation still needed for publication.

## Cost and reproducibility

One RTX 4090 on RunPod Secure Cloud ran for 5 h 51 min including startup and transfers. At $0.89/hour, compute was estimated at $5.21 against a $6 cap. The launcher verified removal. All eight main runs ended at 199,983,104 tokens. This run added 1,280,049,152 main token presentations and 80,216,064 intervention presentations. Checkpoint hashes were verified after lossless decompression. The local artifacts under `rung2_gpu/runs/continuation200/` include compressed restart checkpoints, the code snapshot, data manifests and all 24 sets of measurements. The original 40M inputs remain intact. These large local files are excluded from Git.

The [machine-readable results](continuation_results.json) include per-domain effects, uncertainty estimates and checkpoint digests. From the repository root, reproduce the analysis with `python3 -m paper.continuation_results rung2_gpu/runs/continuation200`. The [auditor](continuation_results.py) checks matching batches, step counts, initialization and data signatures, and recomputes all reported means from per-span arrays.
