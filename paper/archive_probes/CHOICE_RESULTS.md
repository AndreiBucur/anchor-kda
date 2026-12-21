# The shortcut changes which token wins

13 December 2026 · [Protocol](CHOICE_DESIGN.md) · [Time comparison](CHOICE_TIME.md) · [Tables by domain and pair](CHOICE_TABLES.md) · [Manuscript, pages 11–12](../../output/pdf/feedback_and_value_reuse_expanded.pdf)

**The model lost more correct answers.** At 200M training tokens, removing the shared value lowered next-token accuracy by 9.27 percentage points after training with direct feedback and 5.80 after blocking it. The excess was **3.47 points [2.98, 3.99]**, positive in both pairs (+3.38 and +3.56) and both domains (+3.68 Python and +3.26 English). The planned test passed. The paired 95% document interval conditions on the four trained checkpoints.

The intact difference was much smaller. Direct feedback led by 0.39 points [0.15, 0.63]. Deletion reversed that ranking. With the shortcut halved, the excess loss of accuracy was only 0.19 points [−0.05, 0.44]. The result is specific to removing the entire copy. It does not imply a 3.47-point benefit in normal use.

## Which choices changed?

Each row gives a percentage of all target positions, with equal domain weights. Both variants retain their ordinary layers and contextual gates. We remove only the extra copy of the value from the first layer.

| Event after removal | Full feedback | Blocked feedback |
|---|---:|---:|
| Most likely token changed | 39.59% | 33.12% |
| Correct answer became wrong | 11.81% | 8.35% |
| Wrong answer became correct | 2.54% | 2.55% |
| Net accuracy drop | 9.27 pp | 5.80 pp |

The extra rate of losing correct answers was +3.46 points [3.02, 3.91]. The difference in newly correct answers was −0.01 points [−0.21, 0.19]. When the same incorrect prediction remained first, its probability **fell** from 32.54% to 26.66% under full feedback and from 32.29% to 26.84% under blocking. That subset is defined separately in each model. These conditional means cannot diagnose calibration.

**Loss accounting.** Total excess deletion cost was 0.17347 bits per byte. Positions whose predicted token changed contributed 0.16942 [0.14738, 0.19601]. Positions where it stayed the same contributed 0.00405 [−0.00172, 0.00945]. The former is about 98% of the net difference. These groups are selected by each model's response. This is a descriptive partition, with no causal fraction or claim that all probability changes are small.

## Why half strength looks unusually good

For the same prefix, let z1 and z0 be vocabulary logits with the shortcut intact and deleted. Average them before computing loss to obtain Lm. Denote the actual half-strength loss by Lh. The curvature relative to the straight line between the two endpoint losses has two parts.

```
(L1 + L0)/2 − Lh = [(L1 + L0)/2 − Lm] + [Lm − Lh]
```

The first bracket is a property of the scoring rule. Softmax on the average logits gives a probability proportional to the geometric mean of the two endpoint probabilities. Its normalization factor is the sum over tokens of √(p1 p0). The bracket equals the negative base-two log of that factor per prediction, regardless of the correct token. This is the [Bhattacharyya distance for an exponential family](https://arxiv.org/abs/1004.5049). The second bracket measures the remaining loss difference between a true internal intervention and the midpoint of the endpoint logits.

| Training | Curvature | Log-loss term | Remaining term |
|---|---:|---:|---:|
| Full | 0.19670 | 0.12472 | 0.07198 [0.06302, 0.08330] |
| Blocked | 0.11686 | 0.08094 | 0.03592 [0.03033, 0.04344] |
| Difference | 0.07983 | 0.04378 | 0.03606 [0.03194, 0.04054] |

Units are bits per decoded target byte. Under full feedback about 63% of the observed curvature is already present in the scoring rule on the endpoint logits. The actual half-strength model still beats that midpoint. The residual does not identify a particular mechanism inside the network. The midpoint requires two model evaluations and serves solely as a measurement control.

## Did the feedback difference grow with training?

The growth test **failed**. Scoring the same 91 filtered screen windows at both checkpoints gave an excess accuracy drop of 3.16 [2.59, 3.74] points at 40M training tokens and 3.82 [3.19, 4.47] at 200M. Paired growth was +0.66 [−0.08, +1.40] points. The change was +1.32 points for seed 42 and +0.0055 for seed 137. The second seed was essentially flat. Training time, schedule and data order are confounded. These repeated snapshots give no extra training pairs.

## Reproduction and limits

All 36 evaluations ran locally on existing checkpoints, with no training and no new GPU rental. Four checkpoints at 200M tokens each were scored on the 192-window confirmation sample at three settings. The screen had 96 windows and the same three settings for four checkpoints at each of two training ages. Every per-window loss was checked against the earlier route study at a tolerance of 0.000001 bits per byte. Excluding 12 and five exact training-archive matches respectively left 180 confirmation and 91 screen windows. Prior exposure to the aggregate losses makes this a follow-up study. The accuracy contrasts were specified before their measurement.

The model sees only the prefix. Each retained window has 128 targets. Within a window each accuracy numerator is divided by 128, and each loss numerator by the total decoded target bytes. Equal-weight domain means are averaged across the two training pairs. The conditional confidence estimate divides weighted probability mass on unchanged mistakes by their weighted frequency. We used 10,000 paired document resamples within domains. The intervals condition on fixed checkpoints and do not account for training variability or multiple comparisons.

[Measurement code](choice_probe.py) · [Analysis](choice_results.py) · [Table generator](choice_tables.py) · [Tests](../../tests/test_choice.py) *(build optional offline package locally via `python3 -m paper.archive_probes.reviewer_package`)*

With the previous checkpoint and data caches, run `python3 -m paper.archive_probes.choice_probe` and repeat with `--screen`, followed by `python3 -m paper.archive_probes.choice_results` and `python3 -m paper.archive_probes.choice_tables`. The probe reuses completed runs. The offline checker recalculates transition identities, aggregate effects and the loss split from the recorded windows. It checks the fixed-seed means, without rerunning the bootstrap.

[Confirmation measurements](choice_scores.json) · [Screen measurements](choice_time.json) · [Confirmation summary](choice_summary.json) · [Time comparison summary](choice_time_summary.json)
