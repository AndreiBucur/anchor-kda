# Controlling reliance on early and late inputs

13 December 2026 · [Primary design](STEER_DESIGN.md) · [Matched-access control](STEER_CONTROL.md) · [Follow-up design](STEER_REPEAT.md) · [Full tables](STEER_TABLES.md) · [Manuscript, pp. 13–15](../../output/pdf/feedback_and_value_reuse_expanded.pdf)

**We could choose which connection mattered more by suppressing the other gate. We could not reliably preserve ordinary performance while doing so.** In both panels, changing the intended recipient moved sensitivity in the predicted direction at both sites on every start. The preferred input showed no reliable increase in sensitivity over ordinary full feedback. Selective feedback alone failed to steer both sites.

## Can we steer reliance in both directions?

Positive shifts mean removing the same input hurts more when training favors that input. Positive intact costs mean worse ordinary predictions than under full feedback. Differences in bits per byte with paired 95% intervals.

| Method | Intended site | Shift in removal cost | Intact cost vs full |
|---|---|---:|---:|
| Selective feedback | early | +0.000533 [-0.001601, +0.002667] | +0.007095 [+0.002428, +0.011763] |
| Selective feedback | late | +0.001498 [-0.000109, +0.003104] | +0.005829 [+0.000622, +0.011036] |
| Gate penalty | early | +0.006490 [+0.003426, +0.009554] | +0.007391 [+0.003706, +0.011075] |
| Gate penalty | late | +0.006582 [+0.003480, +0.009683] | +0.006298 [-0.002602, +0.015198] |
| Gate penalty, follow-up | early | +0.006664 [+0.004310, +0.009018] | -0.004113 [-0.014652, +0.006426] |
| Gate penalty, follow-up | late | +0.005938 [+0.002676, +0.009201] | +0.001450 [-0.013064, +0.015963] |

| Method | Both shifts | Reversal | Quality at 0.010 | Quality at 0.005 | Stronger transfer vs full |
|---|---|---|---|---|---|
| Selective feedback | Fail | Fail | Fail | Fail | Fail |
| Gate penalty | Pass | Pass | Fail | Fail | Fail |
| Gate penalty, follow-up | Pass | Pass | Fail | Fail | Fail |

The gate penalty passed both shift tests and reversed the ordering of the two removal costs on each panel. Its discouraged gate was nearly silent. On the first panel both upper intact cost bounds exceeded 0.010. In the follow-up only favoring early met that margin. It had failed on the first panel. Neither direction passed the 0.005 margin on either panel. A failed bound means the experiment cannot rule out too much harm. It does not show the true cost exceeds the margin.

## Does the trained model beat a simple switch?

Savings favor the penalty-trained model. Both models have access to the named site and the ordinary path. The final column subtracts savings when neither site is available.

| Panel | Remaining site | Matched saving | Additional saving tied to this site |
|---|---|---:|---:|
| First, six starts | early | -0.002797 [-0.007041, +0.001446] | -0.003400 [-0.010563, +0.003764] |
| First, six starts | late | -0.000102 [-0.016343, +0.016139] | -0.001135 [-0.004034, +0.001765] |
| Second, eight starts | early | +0.011021 [+0.000586, +0.021457] | -0.000122 [-0.002761, +0.002518] |
| Second, eight starts | late | +0.004891 [-0.009213, +0.018996] | -0.001417 [-0.002615, -0.000219] |

On the second panel the early-only comparison favored the trained model by 0.01102 bpb, but the advantage also appeared with both connections removed. Subtracting that general improvement left −0.00012 bpb. No direction passed the selective adaptation test on either panel. This argues against describing the observed reversal as moving knowledge to another layer.

## Does it help after losing both inputs?

The follow-up selected leaving the late gate free as the practical candidate. These rows compare that version against ordinary full feedback.

| Panel | Absolute saving after both cuts | Reduction in joint removal cost | Intact cost |
|---|---:|---:|---:|
| First | +0.002637 [-0.010100, +0.015375] | +0.008935 [+0.002120, +0.015751] | +0.006298 [-0.002602, +0.015198] |
| Second | +0.006308 [-0.008325, +0.020942] | +0.007758 [+0.004192, +0.011324] | +0.001450 [-0.013064, +0.015963] |

The penalty consistently reduced the drop in performance after deletion. Its absolute advantage with both inputs disabled remained uncertain. Neither panel passed the robustness rule. Retain full feedback as the quality reference. Avoid scaling the present penalty or the single-return rule on this evidence.

## What each comparison means

All six versions process the same sequence with the same four layers. The first layer provides one extra value to two later recurrent layers, in blocks two and four. Each gate determines how much of this value is added to the layer's own value. The ordinary network always retains its sequence history.

1. **Full and neither** let the source receive updates through both direct return paths or neither. Blocking the direct return leaves ordinary backpropagation intact.
2. **Return early and return late** stop the gradient through exactly one copy. At identical weights this changes no predictions. Both gates keep learning. This test asks whether the location of a learning signal can determine the location of reliance.
3. **Favor early and favor late** charge a penalty on the opposite gate during training. For example, favor late penalizes the early gate. Both return gradients are available. The penalty is 0.1 times the average squared gate output over the batch, positions and heads, added to mean loss in nats. The penalty can also affect earlier layers through the gate input. The intervention ends at evaluation.

Gate regularization and selective gradient masking have precedents in [What Layers When](https://arxiv.org/pdf/2510.13876#page=3) and [Gradient Routing](https://arxiv.org/abs/2410.04332). We ask whether swapping the intended recipient changes the harm from removing each connection while preserving ordinary quality. The result cannot locate the storage of specific facts, establish a new training paradigm or demonstrate faster inference.

### Stronger controls

The early cost is loss with the early input removed minus ordinary loss. Late cost is defined symmetrically. A positive shift means the same site matters more when it is favored than when the other site is favored. Reversal additionally requires the favored site to matter more within each assignment. A stronger redistribution test compares against ordinary full training. The favored site must become more important and the other less important in each direction.

For the matched-access test we remove the discouraged site in both the trained and reference models. This controls for simply switching off a connection at evaluation. If the trained model predicts better, we subtract its advantage with both sites removed. A positive remainder means that more of its relative advantage depends on the retained input. We specified this control after inspecting two starts. It uses only the other six starts on the first panel and all eight starts in the follow-up.

For whole-shortcut robustness the model must do better in absolute terms when both inputs are disabled, suffer a smaller loss increase, and meet the intact tolerance. Otherwise a worse ordinary model could appear more robust because it had less to lose.

## Reproduction and limits

The initial study used 48 fits across eight starts. The follow-up used 24 fits across eight more starts with different training draws and a separate evaluation panel. Both used the same training pool and previously examined evaluation panels. We specified the follow-up after the first four starts suggested leaving the late gate free might be a useful choice. Fixed coefficient, no sweep, no discarded starts, no new large-model training.

Every fit used 520,604 trainable parameters, 240 MuonAdamW updates, 61,440 target bytes and four evaluation conditions. Each panel contains 256 Python and 256 English windows of 128 target bytes. Training starts, initial weights, batch hashes and initial predictions match within a pair. The first group used three CPU threads per worker and the second used one. Comparisons are paired within groups. Exact byte overlaps with the training pool were excluded by the existing data loaders. Near duplicates can remain.

Reported two-sided 95% Student intervals use seven degrees of freedom for eight starts and five for the six-start control. The intervals are unadjusted. The success rules use the bounds in the written protocols. The 0.010 bits-per-byte tolerance was inherited from earlier studies and may be large relative to the gain from the shortcut. Passing it cannot establish zero quality loss. All estimates are for short training in this one small hybrid.

[Training](steer_probe.py) · [Analysis](steer_results.py) · [Table generation](steer_tables.py) · [Tests](../../tests/test_steer.py) *(build optional verification package locally via `python3 -m paper.archive_probes.reviewer_package`)*

With the previous project caches, run the following from the project root. Completed fits are reused. The offline package recomputes headline statistics from recorded window scores using standard Python. It does not retrain the networks.

```sh
python3 -m paper.archive_probes.steer_probe 0
python3 -m paper.archive_probes.steer_probe 1
python3 -m paper.archive_probes.steer_results
python3 -m paper.archive_probes.steer_probe 0 --repeat
python3 -m paper.archive_probes.steer_probe 1 --repeat
python3 -m paper.archive_probes.steer_results --repeat
python3 -m paper.archive_probes.steer_tables
python3 -m pytest -q tests/test_steer.py
```
