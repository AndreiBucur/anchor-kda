# Does each byte need its own fixed code?

13 December 2026 · [Protocol](CODEBOOK_DESIGN.md) · [Earlier current-token study](REUSE_RESULTS.md) · [Related literature](../FEEDBACK_PRIOR_WORK.md) · [Manuscript](../../output/pdf/feedback_and_value_reuse_expanded.pdf)

**The primary comparison was inconclusive.** Giving each byte a different fixed code saved 0.000035 bits per byte on average against one fixed vector. Its paired 95% interval [−0.008763, +0.008833] covers effects as large as the entire observed benefit of the live shortcut. Neither fixed version clearly beat the ungated model. This experiment cannot show that token identity is irrelevant.

## What changes during learning

The model processes a sequence through its ordinary layers. Two later recurrent layers also receive a shortcut. Their gates still have access to context in all four variants.

- **Live** copies a representation of the current byte from the first layer. The receiving layers can directly teach the source through that copy.
- **Blocked** gives the same information at initialization. The first layer keeps learning in the ordinary network while the shortcut carries no learning signal back to it.
- **Frozen codes** cache the initial live copy for all 256 bytes. The table consumes 96 KiB in FP32, additional to the 520,604 trainable parameters.
- **Single vector** uses the same fixed direction for every byte in each head, with one contextual scalar per head and position. Its four head lengths match the initial table’s respective root mean square lengths, averaged across the vocabulary. The vector occupies 384 bytes. The distribution of directions and the frequency-weighted energy may differ.

## Panel 1

[First worker](codebook0_0.json) · [Second worker](codebook0_1.json) · [All estimates](codebook_summary.json)

| Supply to gate | Intact | Removed | Gain over ungated, 95% interval | Cost vs live, 95% interval | Criteria met |
|---|---:|---:|---:|---:|---|
| Live | 3.547452 | 3.558311 | +0.008755 [+0.003618, +0.013893] | Reference | – |
| Blocked | 3.549606 | 3.557135 | +0.006601 [+0.002887, +0.010316] | +0.002154 [-0.003141, +0.007449] | Yes |
| Single vector | 3.554279 | 3.555796 | +0.001929 [-0.006026, +0.009884] | +0.006827 [+0.001247, +0.012407] | No |
| Frozen codes | 3.554243 | 3.557894 | +0.001964 [-0.003565, +0.007492] | +0.006792 [-0.000353, +0.013937] | No |

| Difference in loss | Python | English | Both, 95% interval | Positive starts |
|---|---:|---:|---:|---:|
| Single vector − frozen codes | -0.002842 | +0.002912 | +0.000035 [-0.008763, +0.008833] | 5/8 |
| Frozen codes − blocked | +0.004310 | +0.004965 | +0.004638 [-0.002303, +0.011578] | 6/8 |
| Blocked − live | +0.003121 | +0.001187 | +0.002154 [-0.003141, +0.007449] | 7/8 |

Per-start savings over the ungated model in bits per byte. Positive favors the shortcut.

| Start | Live | Blocked | Single vector | Frozen codes |
|---|---:|---:|---:|---:|
| 2039 | +0.008651 | +0.004516 | +0.001895 | -0.006147 |
| 2081 | +0.017280 | +0.012146 | +0.008483 | +0.010718 |
| 2143 | +0.002630 | +0.000970 | +0.001499 | +0.011631 |
| 2203 | +0.005433 | +0.005086 | -0.001243 | +0.005675 |
| 2281 | +0.009077 | +0.002920 | -0.010428 | -0.000532 |
| 2347 | +0.002854 | +0.013820 | -0.008695 | -0.003119 |
| 2417 | +0.018629 | +0.007981 | +0.019503 | +0.000092 |
| 2503 | +0.005488 | +0.005373 | +0.004416 | -0.002606 |

## Panel 2

[First worker](codebook1_0.json) · [Second worker](codebook1_1.json) · [All estimates](codebook_check.json)

| Supply to gate | Intact | Removed | Gain over ungated, 95% interval | Cost vs live, 95% interval | Criteria met |
|---|---:|---:|---:|---:|---|
| Live | 3.572168 | 3.581412 | +0.010485 [+0.002355, +0.018614] | Reference | – |
| Blocked | 3.576967 | 3.584147 | +0.005685 [-0.005466, +0.016837] | +0.004799 [-0.004786, +0.014384] | No |

| Difference in loss | Python | English | Both, 95% interval | Positive starts |
|---|---:|---:|---:|---:|
| Blocked − live | +0.002260 | +0.007339 | +0.004799 [-0.004786, +0.014384] | 7/8 |

Per-start savings over the ungated model in bits per byte. Positive favors the shortcut.

| Start | Live | Blocked |
|---|---:|---:|
| 2609 | +0.014137 | +0.009673 |
| 2683 | +0.008142 | +0.028561 |
| 2741 | +0.009533 | +0.007965 |
| 2819 | +0.006822 | -0.001073 |
| 2887 | +0.003945 | -0.010825 |
| 2963 | +0.009443 | -0.005224 |
| 3011 | -0.000285 | -0.003004 |
| 3083 | +0.032140 | +0.019409 |

## What survived the follow-up

Only the blocked variant met the first-panel rule. It beat the ungated control on 8/8 starts, then 4/8 on the other panel. Its second-panel upper cost bound of 0.014384 exceeds the agreed 0.010 bpb margin and its lower saving bound is negative. Neither criterion held. The live shortcut beat blocking in 7/8 starts in each panel, with mean effects too uncertain to claim superiority. The second-panel reversal at start 2683 favored blocking by 0.020419 bpb. We retained that start.

**Exploratory paired contrast.** The extra loss from removing the shortcut was larger with direct feedback on 8/8 and 7/8 starts, respectively. Compute the removed-minus-intact difference for each model, then subtract blocked from live within each start.

| Panel | Live minus blocked after removal | Extra removal cost with feedback |
|---|---:|---:|
| 1 | +0.001175 [−0.004847, +0.007198] | +0.003329 [+0.001060, +0.005599] |
| 2 | −0.002735 [−0.013571, +0.008101] | +0.002064 [+0.000255, +0.003874] |

The mean gap after removal changes sign. A model can rely more heavily on a path without its damaged performance getting consistently worse. This is the same qualitative distinction seen with the four-position copy. These studies reuse training starts, so they cannot count as new independent replications of that earlier study.

## Does partial removal tell the same story?

A further exploratory check reuses the saved half-strength predictions. The second half of removal cost more than the first half on all eight starts of each panel, for both live and blocked models. These are paired variants on the same starts. The difference is loss at zero plus loss at full strength minus twice loss at half strength.

| Panel | Live, second half minus first | Blocked, second half minus first | Extra cost of halving under live feedback |
|---|---:|---:|---:|
| 1 | +0.007206 [+0.003465, +0.010947] | +0.004932 [+0.003016, +0.006848] | +0.000528 [−0.000306, +0.001361] |
| 2 | +0.004960 [+0.002799, +0.007121] | +0.003557 [+0.002123, +0.004991] | +0.000331 [−0.000496, +0.001158] |

At half strength the difference in sensitivity between training methods is uncertain on both panels. The strongest evidence concerns complete removal. Three operating points cannot establish the shape between them or isolate the effect of nonlinear prediction loss.

## Methods and decision

We added 24 fits and then eight according to the prewritten selection rule. All use the previous 520K-parameter training setup, 240 updates of 256 target bytes, matched starts and draws, identical initial predictions, and 256 evaluation windows each for Python and English. Reference outcomes were known before fitting the controls. Both panels use disjoint starts and evaluation documents, with a common training pool. Intervals are paired two-sided 95% Student intervals over eight starts per panel, unadjusted for multiplicity. Score files include window losses and half-strength results.

Keep the live shortcut for further evaluation. These data do not establish which individual component is necessary. A stronger test would vary only the feedback path at larger scale on new training starts. The existing 68M checkpoints use the original four-position copy.

[Training](codebook_probe.py) · [Analysis](codebook_results.py) · [Checks](../../tests/test_codebook.py) *(build optional offline package locally via `python3 -m paper.archive_probes.reviewer_package`)*. With the previous project data available, run `python3 -m paper.archive_probes.codebook_probe 0` and repeat with worker 1. Run `python3 -m paper.archive_probes.codebook_results` before using `--second` on both workers and the analysis command. Saved fits are reused. The offline checker recalculates headline statistics without the training data.
