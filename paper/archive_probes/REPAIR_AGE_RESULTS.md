# Does ordinary training explain less of the gain at a later checkpoint?

13 December 2026 · [Protocol](REPAIR_AGE_DESIGN.md) · [Full tables and sensitivity](REPAIR_AGE_TABLES.md) · [Paper, page 19](../../output/pdf/feedback_and_value_reuse_expanded.pdf)

**Ordinary gains showed no clear decline as the models improved. Removing one input raised average loss by 0.01214 bits per byte at step 240 and by 0.02948 at step 960, a factor of 2.43.** At step 960, practicing with the input missing saved an extra 0.00293 bits per byte. After restoration it trailed ordinary training by 0.00103. Label repair still left a gap of 0.01663 to the intact teacher.

## What changed?

We continued the same eight small language models from the second [repair group](REPAIR_RESULTS.md). Each reproduced its original initialization, batches, training history and held-out losses and accuracies exactly at 240 updates. We kept each optimizer running for 720 further updates at the final learning rate. Each 520,604-parameter model saw 245,760 target presentations by step 960. The resulting models have more training. They need not be near convergence.

One copy of an earlier layer’s output goes to two different layers. We removed one input at a time and trained a small matrix on the surviving input. Imitation uses the intact model’s predictions. Label training uses the correct next byte. Ordinary adaptation also uses labels but keeps both inputs available during fitting. Each adjustment trained 2,304 parameters for 64 AdamW updates on the original first 16,384 targets, with no change to the rest of the model. The step-240 scores come from the earlier study and the step-960 scores from this one.

## Primary test

The first two rows show teacher loss and the loss increase from removing one input. The following three rows show savings versus no update with that same input missing. The final row compares ordinary adaptation against no update with both inputs present. Values are bits per target byte. Intervals are paired two-sided 95% Student intervals across eight training starts, averaging the two sites **within** a start. Positive changes mean a quantity shrank with training.

| Quantity | Step 240 | Step 960 | 240 minus 960 |
|---|---:|---:|---:|
| Intact teacher loss | +3.565479 [+3.556855, +3.574103] | +3.066245 [+3.053853, +3.078638] | +0.499234 [+0.483995, +0.514472] |
| Deletion cost before adaptation | +0.012142 [+0.006133, +0.018151] | +0.029480 [+0.021564, +0.037396] | -0.017338 [-0.026679, -0.007997] |
| Ordinary saving under damage | +0.009257 [+0.007122, +0.011393] | +0.009929 [+0.007983, +0.011875] | -0.000672 [-0.003931, +0.002587] |
| Label saving under damage | +0.011349 [+0.008736, +0.013961] | +0.012855 [+0.010469, +0.015240] | -0.001506 [-0.004135, +0.001123] |
| Imitation saving under damage | +0.003869 [+0.001695, +0.006043] | +0.006080 [+0.003593, +0.008567] | -0.002211 [-0.004728, +0.000306] |
| Ordinary saving when intact | +0.008941 [+0.006797, +0.011085] | +0.009800 [+0.007812, +0.011789] | -0.000859 [-0.004300, +0.002582] |

The primary rule requires positive lower bounds for the decrease in intact teacher loss and in ordinary savings under damage. **Did not pass.** We use the absolute changes to avoid unstable percentages when a gain is small or switches sign.

## What was specific to a missing input?

Practice advantage compares label training with the other input removed versus the same training with it present. A positive interaction means the advantage was larger under damage than after restoration. The residual gap compares the adjusted model missing one input with its original intact teacher. The restored cost compares the adjusted and original models after both inputs return. A positive gap or cost means higher loss. Divergence reduction measures how closely predictions match the original model.

| Quantity | Step 240 | Step 960 | 240 minus 960 |
|---|---:|---:|---:|
| Labels over imitation | +0.007480 [+0.005127, +0.009833] | +0.006774 [+0.004249, +0.009300] | +0.000705 [-0.003595, +0.005006] |
| Practice advantage under damage | +0.002092 [+0.000673, +0.003510] | +0.002926 [+0.001683, +0.004168] | -0.000834 [-0.002125, +0.000457] |
| Practice advantage when intact | -0.000743 [-0.001676, +0.000189] | -0.001031 [-0.001760, -0.000302] | +0.000287 [-0.000086, +0.000661] |
| Difference of practice advantages | +0.002835 [+0.000627, +0.005043] | +0.003956 [+0.002313, +0.005599] | -0.001121 [-0.002459, +0.000216] |
| Label cost after restoration | -0.008198 [-0.010451, -0.005944] | -0.008770 [-0.010661, -0.006879] | +0.000572 [-0.002767, +0.003911] |
| Label gap to intact teacher | +0.000793 [-0.004312, +0.005899] | +0.016625 [+0.008925, +0.024326] | -0.015832 [-0.026653, -0.005011] |
| Imitation cost after restoration | +0.001736 [+0.000069, +0.003404] | +0.003072 [+0.002339, +0.003805] | -0.001336 [-0.002691, +0.000020] |
| Imitation gap to intact teacher | +0.008273 [+0.004154, +0.012391] | +0.023399 [+0.017795, +0.029004] | -0.015127 [-0.022031, -0.008222] |
| Divergence reduction by imitation | +0.003380 [+0.001343, +0.005417] | +0.005475 [+0.003874, +0.007077] | -0.002095 [-0.003972, -0.000218] |
| Divergence reduction by labels | -0.000299 [-0.002475, +0.001876] | -0.000424 [-0.001594, +0.000745] | +0.000125 [-0.002474, +0.002724] |

The mean deletion cost rose from 0.012142 to 0.029480 bpb. The paired increase was 0.017338 [0.007997, 0.026679]. Seven of eight starts showed an increase, and the increases were positive on average for Python and English and for each site. This secondary result concerns reliance on the shared input. It does not show that the later model became worse overall. Even with a missing input, the later model’s average loss was lower.

At 960 steps, ordinary training delivered about 77% of the mean saving achieved by label training under damage. Practicing under damage gave a further 0.002926 bpb, with a positive lower bound at each site. After restoration the same weights still beat the unadapted intact model by 0.008770 bpb on average, but trailed ordinary training by 0.001031 bpb. There is a trade-off relative to the ordinary update. The change in practice advantage across ages was uncertain.

Both sites separately had positive lower bounds for the practice advantage under damage and the interaction at 960 steps. At 240 the two-site mean passed those tests, while neither site individually passed both. The earlier analysis tested each site separately. We retained its original conclusion and treat the current step-240 average as a reanalysis of known outcomes. The step-960 rule was recorded before continuation.

Under damage the later label-trained model still fell short of its intact teacher in all eight starts after averaging the two sites. The mean remaining gap grew by 0.015832 [0.005011, 0.026653] bpb. Imitation better matched teacher probabilities, while true-label adaptation gave lower held-out loss at both ages. These secondary results deserve an independent check.

| Decision under the recorded criteria | 240 | 960 |
|---|---|---|
| Specific advantage of practicing with one input missing | Pass | Pass |
| Specific advantage with improved prediction and acceptable restored cost | Pass | Pass |
| Partial repair by imitation | Pass | Pass |
| Full replacement by imitation | Fail | Fail |

The practice rule requires positive lower bounds on both the advantage under damage and the interaction. The utility rule also requires a positive lower bound on label savings and a restored cost upper bound below 0.010. The [original imitation criteria](REPAIR_DESIGN.md) are applied here to the two-site mean. Those decisions answer a different question from passing separately at both sites. The [site and domain tables](REPAIR_AGE_TABLES.md) give the disaggregated estimates. All intervals are unadjusted.

## What this leaves open

The same 256 Python and 256 English windows of 128 targets were used at both checkpoints. These are known starts and a known panel. Matching the first 64 adaptation batches across time makes those examples older by step 960. Time, data exposure and accumulated optimizer history change together. This cannot tell us whether different replay examples, a different schedule, full-model updates or larger models would reproduce the result. We measured prediction after a known failure, with no inference speed claim.

## Reproduction

From the repository root with the earlier cached training data available, run each worker once. Completed groups are reused. The workers cache the two model states per start locally under `rung2_gpu/runs/repair_age`. Those files contain weights and metadata. Exact optimizer continuation occurs within a worker process. For re-evaluation, `paper.archive_probes.repair_age.load_checkpoint(seed, step)` checks the saved hash and loads a frozen CPU model.

```sh
for i in 0 1 2 3; do python3 -m paper.archive_probes.repair_age "$i"; done
python3 -m paper.archive_probes.repair_age_results
python3 -m pytest -q tests/test_repair_age.py
```

[Training](repair_age.py) · [Analysis](repair_age_results.py) · [Estimates](repair_age_summary.json) · [Tests](../../tests/test_repair_age.py) *(build optional offline package locally via `python3 -m paper.archive_probes.reviewer_package`)*

The offline checker recomputes paired means and intervals from individual window scores and checks the archived training prefix. It does not retrain the models or independently verify logit equality. During evaluation, cutting the trained input reproduced the unmodified model's logits exactly for both states of the other input.
