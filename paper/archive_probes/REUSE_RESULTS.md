# A shortcut becomes important even when its accuracy gain is uncertain

13 December 2026 · [Expanded draft](../../output/pdf/feedback_and_value_reuse_expanded.pdf) · [Supplementary tables](REUSE_TABLES.md) · [Earlier study](ROUTE_RESULTS.md) · [Prior research](../FEEDBACK_PRIOR_WORK.md) · [Timeline](../../lab/TIMELINE.md)

**All eight new small-model pairs relied more heavily on the shortcut when it carried direct training feedback.** This repeats the direction observed in the two larger pairs. The effect on ordinary predictions is less consistent. Training with the shortcut missing sometimes made the model look more robust because it was worse when everything was working.

## 1. Independent training with the same hybrid blocks

We trained a fresh four-layer KDA/MLA hybrid from eight starting points on byte prediction. Within each start the six versions saw identical training examples and had exactly equal shared weights and first-batch predictions. The three KDA layers and one softmax layer use the original block implementations. These smaller models have two recipients instead of eight. Each start changes the weights and the order and selection of training examples. The earlier 68M observations are separate evidence.

| Outcome | Mean bpb difference | Paired 95% interval | Positive starts |
|---|---:|---:|---:|
| Additional loss from deleting the shortcut after direct feedback | +0.005173 | [+0.002513, +0.007833] | 8/8 |
| Intact advantage over blocked feedback | +0.003569 | [−0.002597, +0.009735] | 6/8 |
| Intact advantage over the original without the shortcut | +0.006778 | [+0.000020, +0.013535] | 7/8 |
| Intact cost of training with 25% removal | +0.009116 | [+0.003238, +0.014993] | 8/8 |
| Saving from that training when the shortcut is absent | +0.000075 | [−0.006836, +0.006986] | 3/8 |

The [transfer test](REUSE_DESIGN.md) passed for reliance. The ungated comparison is marginal and secondary. Its lower interval bound is very close to zero. Do not combine the different scales into one ten-seed test. These are different training regimes.

**A misleading robustness score.** Random removal lowered the deletion penalty by 0.009190 bpb, of which 0.009116 came from worse intact loss. This is an accounting identity. If the intact model gets worse while the damaged model stays the same, their gap shrinks. The joint success rule failed both requirements. Even with the shortcut absent on half of predictions, training with removal lost 0.004520 bpb on average. A mean break-even rate around 99% depends on a near-zero estimated saving, and has no credible operational interpretation. With blocked feedback the reduction in penalty was smaller. The exploratory difference between the two reductions was 0.004251 [0.001171, 0.007330].

**Follow-up selection.** The constant 0.75 control outperformed random removal on all eight intact comparisons at test scale 1. At its own 0.75 deployment setting it averaged 3.547898 versus 3.549430 for ordinary full feedback. Under deletion it averaged 3.554534 versus 3.561642. The latter comparison motivated a [separate confirmation](STEADY_DESIGN.md). It was selected after seeing the results, so the independent comparison matters more.

## 2. Where the larger model uses the shortcut

We [split the eight recipients](DEPTH_DESIGN.md) of the 200M checkpoints into two nonoverlapping groups. Cutting all eight from the source or at the destinations gave the same calibration scores. The estimates use the earlier confirmation documents after dropping the 12 exact training-archive matches, leaving 85 Python and 95 English windows.

| Deletion cost in bpb | Full feedback | Blocked | Additional cost under full feedback |
|---|---:|---:|---:|
| First four recipients | 0.03599 | 0.03004 | 0.00596 |
| Last four recipients | 0.32527 | 0.18388 | 0.14138 |
| Interaction between halves | 0.10985 | 0.08372 | 0.02613 |
| All eight | 0.47111 | 0.29764 | 0.17347 |

Under full feedback the last four cost about nine times as much to remove as the first four, with ratios 8.87 and 9.21 by seed. The two separate removals understate the cost of removing both halves. The full-minus-blocked interaction difference was +0.03070 and +0.02157, pooled +0.02613 [0.02094, 0.03159]. This met the prediction. Alternating odd versus even recipients gave +0.03866 [0.02851, 0.04900]. A positive loss interaction can arise from compensation, downstream computation or the final nonlinear scoring rule. It cannot identify a circuit or prove intentional backup behavior.

## 3. What the shortcut carries

The source has only four direct inputs. Its ordinary computation stayed untouched while we [isolated contributions](TAPS_DESIGN.md) to the copy reused at later layers. The panel was the earlier 91 archive-filtered screening windows, distinct from the depth panel. All of these tests reuse the same four trained checkpoints.

- **Current token alone.** Loss rose 0.000264 [−0.000189, +0.000712] under full feedback. The copied representation in this condition is a deterministic function of the current input token. The gates, ordinary residual path and recurrent states can still use history.
- **Previous three tokens alone.** Loss rose 0.49968 [0.38156, 0.66338], close to the 0.54244 cost of removing the copy entirely on this panel. The past-only minus current-only gap was 0.49941 with feedback and 0.31789 with blocking.
- **Equal-sized edits.** With full feedback, mean squared change relative to squared source length was 0.67% for current-only and 92.72% for past-only. When both edits were shortened to the smaller per-token, per-head distance, the gap was −0.000165 [−0.000726, +0.000441]. This control tests sensitivity near the intact source. It supplies no evidence that one equally strong perturbation generally matters more. The source substitutions measure loss, not an information fraction.
- **Initialization matters.** The current convolution coefficient starts at one, with earlier coefficients drawn at standard deviation 0.05. Earlier taps accounted for 0.92% of squared first-value filter weights under feedback at 40M and 0.71% at 200M. With blocking these shares were 1.88% and 2.22%. With the ungated original they were 1.45% and 1.55%. The first query and key filter shares also differ from the value filter shares. These are descriptive weight statistics measured on [12 verified files](tap_weights.json). A coefficient share is different from the corresponding activation change.

**Interpretation.** Direct feedback predicts reliance more reliably here than improvement in intact predictions. On these models a copy containing little beyond the current token supports almost all of the intact result. One plausible role for the connection is to make local token features available again late in the network. The experiment leaves open whether training such a simplified connection from the start would work, whether a single late destination would suffice, and how the role changes in larger networks. No evidence here establishes improved distant recall or superior training efficiency.

## 4. Constant attenuation did not survive independent testing

Eight additional starts compared the original, full strength and fixed 0.75 training on different evaluation documents. At inference each trained model used its ordinary multiplier, then both gated models were tested without the shortcut. This [fixed test](STEADY_DESIGN.md) failed both criteria. The saving from attenuation after removal changed from +0.007109 in the exploratory study to −0.002325 [−0.009615, +0.004966] on the new starts, with only 3/8 wins. The intact cost was +0.005797 [−0.000221, +0.011814], whose upper bound exceeds the tolerance of +0.010. Although the relative deletion penalty shrank on 7/8 starts, neither better damaged performance nor sufficiently small intact harm was established.

**A more useful result came from the control.** The full version beat the ungated original in all eight confirmation starts by a mean 0.013430 bpb [0.005931, 0.020929], following 7/8 wins on the first panel. This is a secondary comparison. Full versus original changes both access to the first value and the direct training gradient. It cannot attribute the improvement to feedback alone. The comparison with a blocked model in the first experiment remains the relevant control for that question.

The practical choice within this small hybrid is to retain the ordinary full shortcut as the reference. Avoid repeating either weakening strategy unchanged. The source and destination tests below evaluate a different idea motivated by the 68M observations.

## 5. Training with fewer source positions or destinations

[Protocol](LOCAL_DESIGN.md) · [Raw scores 0](local_0.json) · [Raw scores 1](local_1.json) · [Summary](local_summary.json)

These additional 24 models reuse the eight starts from section 1. We altered which positions feed the copied vector, which blocks receive it, or both. The ordinary first-layer value and all of its convolution taps remain available on the original path. We checked that the current-only copy exactly matches the corresponding inference substitution and carries no direct gradient to the three earlier convolution taps. We checked the final-only implementation against disabling the earlier recipient in a full model. It removes 388 gate parameters. The implementation uses hooks for the experiment and makes no speed claim.

All three versions stayed within the predeclared +0.010 bpb bound against full training and beat the ungated model by the paired interval criterion. These modest results are exploratory. None showed a clear improvement over full training.

| Copy and destinations | Cost vs full [95% interval] | Saving vs original [95% interval] |
|---|---:|---:|
| Current token, both | −0.001978 [−0.006181, +0.002225] | +0.008755 [+0.003618, +0.013893] |
| Four positions, final only | +0.001751 [−0.004579, +0.008081] | +0.005026 [+0.001337, +0.008715] |
| Current token, final only | +0.001650 [−0.001975, +0.005274] | +0.005128 [+0.000374, +0.009882] |

The interaction between simplifying the copy and restricting its destinations was +0.001876 [−0.004401, +0.008153]. Allowing fewer destinations changes both the forward computation and the number of direct feedback paths. There is no measured hardware speed advantage.

**Second-panel check.** The current-only version with both destinations beat the ungated control on 8/8 first-panel starts. We [fixed that version](CURRENT_CHECK.md) before fitting it to the eight starts from section 4. We already knew the full and original results for those starts, so this is a follow-up on disjoint data with known controls. [Scores 0](current_0.json) · [Scores 1](current_1.json) · [Summary](current_summary.json)

The version copying only the current token beat the ungated model on 7/8 second-panel starts. Its advantage was +0.010485 bpb [0.002355, 0.018614]. Its cost versus full training was +0.002946 [−0.001784, +0.007675]. It met both criteria again, with an ordinary loss slightly higher than full training on average this time. The sign of that last comparison changed across panels. There is no basis to claim superiority, measured speedup or general equivalence.

The most defensible new hypothesis is that, for these KDA hybrids, making the current input directly available to late value computations can capture much of the benefit of reusing the richer first value. The ordinary network, including its access to previous tokens, remains intact. Token-indexed values have [prior art](../FEEDBACK_PRIOR_WORK.md). The contribution is the combination of training controls and targeted measurements, subject to independent review. The strongest unresolved question is whether training with a current-only copy preserves performance at 68M.

## Methods and reproduction

An optional offline review package (build locally via `python3 -m paper.archive_probes.reviewer_package`) includes the manuscript, protocol notes, individual score arrays, file hashes and a [standard-library checker](../verify_feedback.py). Extract it and run `python3 verify_feedback.py` from its folder. This independently recomputes headline comparisons from the recorded scores. Retraining and the document bootstrap require the separate project code.

[Training scores 0](reuse_0.json) · [Training scores 1](reuse_1.json) · [Constant multiplier confirmation 0](steady_0.json) · [Confirmation 1](steady_1.json) · [Depth](depth_scores.json) · [Source content](taps_scores.json) · [Coefficient audit](tap_weights.json) · [Analysis](reuse_results.py) · [Summary](reuse_summary.json) · [Confirmation summary](steady_summary.json)

- Across the two sets of eight starts we ran 104 training jobs of 61,440 target bytes each, totaling 6,389,760 presentations including paired repetitions. Each seed defines its own draws. Pairing is by seed, never by evaluation token. The 95% Student intervals use seven degrees of freedom in each study. Two-sided intervals were not adjusted for multiple comparisons. Domain differences and comparisons outside the written predictions are exploratory.
- All 512 new windows for the first study have separate validation IDs from earlier panels. Exact matches to the byte training pool were rejected. The English stream retried a network request after all samples were saved and was stopped after checking sizes and hashes. The second study uses the disjoint earlier clipping panel. Document sources are CodeParrot Clean and FineWeb-Edu sample-10BT. See the [Python IDs](reuse_code.json) and [English IDs](reuse_eng.json). Near duplicates can remain.
- The checkpoint studies use the original model and example hashes. The first calibration failed with a difference of 0.0000000264 bpb using three CPU threads. Restoring the original four threads passed the original tolerance without changing thresholds. No intervention score from the failed calibration was used. Ten thousand paired resamples within domain hold both training seeds fixed. The same document indices are used across training conditions, interventions and seeds. Unfiltered sensitivity estimates are included in the supplement.
- Rebuild summary files with the following commands. Use the same project dependencies as the earlier [checkpoint study](ROUTE_RESULTS.md). The optional `--rebuild` on the reuse and steady analysis modules also checks cached training inputs and initialization. The expanded PDF uses ReportLab and local Arial and Georgia fonts.

```sh
python3 -m paper.archive_probes.reuse_results
python3 -m paper.archive_probes.steady_results
python3 -m paper.archive_probes.local_results
python3 -m paper.archive_probes.reuse_tables > paper/archive_probes/REUSE_TABLES.md
python3 -m paper.archive_probes.route_paper --expanded
python3 -m pytest -q tests/test_reuse.py tests/test_replica.py
```

For a fresh experiment in a separate working copy with the original caches, collect data via `python3 -m paper.archive_probes.reuse_data code` and `python3 -m paper.archive_probes.reuse_data eng`. Verify hashes before scoring. The training modules [reuse_probe](reuse_probe.py), [steady_probe](steady_probe.py) and [local_probe](local_probe.py) each take worker 0 and 1. The archived model probes [depth_probe](depth_probe.py), [taps_probe](taps_probe.py) and [tap_weights](tap_weights.py) take no arguments. Add `--second` when running the two local_probe workers for the second-panel current-only check. Run with `python3 -m paper.archive_probes.MODULE` using the respective module name. Preserve the existing files in the original working copy. Training and scoring resume saved results if present.

**68M status.** The [third-pair protocol](REPLICA_DESIGN.md), [training job](../../rung2_gpu/replicate_feedback.py) and [Secure Cloud transfer code](../../rung2_gpu/secure_replica.py) were prepared. Two synthetic CPU training paths, a local data packaging check and duration-limit tests passed. No live cloud launch or GPU training occurred. The one-use credential used by previous launches was unavailable for a new job. GPU behavior is unverified. The $25 run remains on hold.
