# Delayed feedback did not clear the scaling threshold

**Decision.** Keep the larger experiment on hold. In six fresh Gated DeltaNet runs, changing feedback direction late in training beat the original model five times. Keeping the same prediction connection with direct feedback blocked also beat the original five times. The head-to-head comparison between late and blocked feedback split three to three. The improvement over the original cannot be attributed to delayed feedback.

## The two tests required in advance

The [design](TIMING_DESIGN.md) required late direction-only feedback to beat both controls with a positive lower endpoint of each paired 95% interval. Neither passed. Positive differences mean that late direction reduced prediction loss.

| Comparison | Loss saved in bits per 1,000 bytes | 95% interval | Wins |
|---|---:|---:|---:|
| Original model | +7.21 | [−9.50, +23.93] | 5/6 |
| Same connection with direct feedback blocked | −0.87 | [−7.54, +5.80] | 3/6 |

Late direction averaged 0.22% lower loss than the original and 0.027% higher loss than the blocked version. The latter comparison isolates the direct path more closely. In a post hoc comparison, the blocked model's 0.25% mean reduction against the original also had an interval spanning zero. These data allow both small benefits and small costs.

## What we learned

- **Timing.** Late direction beat early direction in four of six runs. Mean loss improved on English and worsened on Python. The paired interval crossed zero. Early and late feedback each ran for 120 steps, but clipping occurred on 91% of early updates and 51% of late updates. The mean first-block projection update was about 2.7 times as large early. This experiment compares two training schedules and leaves the effect of model maturity unresolved.
- **Direction and strength.** In the [previous screen](TRANSFER_RESULTS.md), late direction beat blocking and full restoration on three of three Gated DeltaNet seeds under this optimizer recipe. It won three of six against each here, and three of six against late strength. New examples, seeds and a 25% longer schedule changed together. We cannot identify which change mattered.
- **Adaptive feedback.** The sign-based rule was active on about 55% of updates. It lost to blocking and to always using direction on every seed. Relative to blocking, mean loss rose 0.01487 bits per byte, about 0.46%. This is an exploratory negative result for this specific rule. Gradient agreement within a batch did not produce a better schedule here. No random switch control was included, so the cost of switching itself is unknown.

## Implication for the paper

The [prior-work review](../FEEDBACK_PRIOR_WORK.md) documents substantial precedents for the connection and the feedback rules. The strongest existing result remains the [KDA checkpoint intervention](../RESULTS_200M.md). This experiment limits its generality. For the paper, present the two studies side by side and make clear that the architectures, scale, data representation, learning rates and clipping histories differ. Do not claim a universal learning rule or a benefit of waiting for a model to mature.

A more informative next comparison would hold scale, data representation and training schedule fixed between the KDA and Gated DeltaNet implementations. Compare the same blocked, full, direction and strength interventions at shared checkpoints within each family. Estimate the difference in treatment effects between architectures directly. This would test the source of the apparent disagreement. No such run has been launched.

## What the interventions isolate

The [design](TIMING_DESIGN.md) fixed the primary endpoint and paired tests before training. The original model has no extra connection. All other schedules use the same signed, trainable gate that lets later layers reuse the first layer's value. With the gate in place, the network can still train through its ordinary path when direct feedback is blocked. Blocking preserves the forward computation at equal weights. Training then changes the weights differently.

Write **g** for the ordinary gradient at that first value and **d** for feedback through its additional uses. Full feedback gives **g + d**. Direction-only uses the direction of **g + d** at the length of **g**. Strength-only uses the direction of **g** at the length of **g + d**. One length is computed over the activation tensor for the minibatch. The adaptive arm chooses direction-only when **g** and **d** have a positive dot product and otherwise uses **g**. It uses no validation data to decide. Its binary decision is adapted from [Du et al.](https://arxiv.org/pdf/1812.02224#page=4), who compared gradients from different losses.

The early-only schedule uses direction feedback on updates 1–120. The late schedules branch from the same blocked checkpoint after 240 updates, with the same Adam moments, Muon buffers and remaining 120 batches. The two always-on schedules start at step 1. The adaptive arm runs throughout. All three late branches use the same forward gate and have the same loss on the first batch after the split. The early and late schedules match exposure count. Their learning rates, optimization histories and input windows differ.

Each schedule uses a four-layer Gated DeltaNet of width 96 with four heads, with 513,648 parameters for the original or 514,812 when gated. The fixed hybrid optimizer uses Muon for eligible matrices and AdamW for other weights at base rates of 0.015 and 0.002. A 32-step warmup multiplies a cosine decay to 25% of these rates. Global gradients are clipped at one. Update norms measure the actual change of the first block's combined query, key and value projection after optimization. They include weight decay. This is a different quantity from the first value's activation gradient. The intervention changes what is fed to the optimizer and cannot independently control all downstream updates.

## Data and uncertainty

Each full schedule has 360 updates with four 128-byte sequences per update, compared with 288 updates in the [earlier screen](TRANSFER_RESULTS.md). The six new seeds share a training pool but draw different batches. Each seed has six full runs and three shorter branches. That is 54 recorded arms and 7,741,440 training byte presentations counting the shared prefixes once. There are **six** training replicates for a contrast. All models were trained locally on CPU in FP32, with no paid GPU use.

Evaluation uses 256 previously unused Python repository IDs and 256 previously unused English document IDs. The [collector](timing_data.py) verified each prior pilot validation token stream against its source and excluded the prior continuation IDs. It took one centered 129-byte window per eligible document. Each domain supplies 32,768 scored bytes. Five initial Python candidates were identical to sequences in the training pool despite having different IDs. We excluded exact matches before training and collected replacements. Exact matching cannot rule out partial or near duplicates. The English stream stayed open after writing the complete sample and was stopped. Both datasets were reloaded and verified before scoring.

Loss is mean bits per byte, weighted equally across domains. Lower is better. The reported intervals use a two-sided paired Student t calculation over the six training seeds, with five degrees of freedom. They are conditional on this evaluation sample. They assume approximately normal paired differences and are sensitive to individual seeds. A wide interval crossing zero leaves room for harm or benefit. The two main comparisons must both pass. Secondary intervals are descriptive without multiple-comparison adjustment. Training is short, uses byte prediction, and relies on a single architecture and optimizer recipe selected from earlier results. No result here establishes generality or convergence at larger scale.

## Reproduction

The [probe](timing_probe.py) saved per-example losses and diagnostics in [worker 0](timing_0.json) and [worker 1](timing_1.json). Both files include the design hash and data signatures. The [analysis](timing_results.py) verifies pairing, parameter counts, branch starts, batches and per-example results before computing the following tables. From the project root, run `python3 -m paper.archive_probes.timing_results`. Add `--json` to print the contrasts or `--check-inputs` to verify local data, starting weights and input batches. The cached source streams are required for reconstructions. The [tests](../../tests/test_timing_probe.py) include exact branch replay, direction control, validation of the interval calculation and detection of altered results.

To regenerate the data with the old pilot and continuation caches present, run `python3 -m paper.archive_probes.timing_data code` and `python3 -m paper.archive_probes.timing_data eng`. The external dataset streams can change, so check signatures against the original results. To replay training to unused file paths, run `python3 -m paper.archive_probes.timing_probe 0 --out /tmp/replay0.json` and `python3 -m paper.archive_probes.timing_probe 1 --out /tmp/replay1.json`.

## Endpoint by schedule

| Schedule | Loss | Python | English | Clipped in last third | Mean final-third QKV update norm |
|---|---:|---:|---:|---:|---:|
| Original | 3.254892 | 3.424879 | 3.084904 | 47.1% | 0.069570 |
| Blocked | 3.246807 | 3.417651 | 3.075964 | 49.9% | 0.069783 |
| Always full | 3.252564 | 3.424663 | 3.080465 | 50.8% | 0.069592 |
| Always direction | 3.248779 | 3.418063 | 3.079495 | 52.9% | 0.069919 |
| Early direction | 3.249584 | 3.418361 | 3.080808 | 53.3% | 0.069751 |
| Adaptive direction | 3.261677 | 3.434739 | 3.088616 | 53.3% | 0.069799 |
| Late full | 3.247182 | 3.419297 | 3.075066 | 53.5% | 0.069732 |
| Late direction | 3.247678 | 3.419796 | 3.075559 | 51.2% | 0.069787 |
| Late strength | 3.246816 | 3.417173 | 3.076458 | 50.6% | 0.069824 |

Adaptive feedback was active on 52.6%, 57.8%, 53.3% of steps in the first, middle and last thirds respectively.

### Optimization during the two matched windows

| Active window | Clipped steps | Mean QKV update norm |
|---|---:|---:|
| Early direction | 91.4% | 0.190683 |
| Late direction | 51.2% | 0.069787 |

These diagnostics include the optimizer's normal update. They do not measure the size of the extra contribution in isolation.

## Paired improvements in bits per byte

Positive differences favor the first schedule. Intervals use the paired differences across seeds.

| Treatment vs control | Mean | 95% interval | Wins | Python | English |
|---|---:|---:|---:|---:|---:|
| Late direction vs Original | +0.007214 | [-0.009502, +0.023930] | 5/6 | +0.005083 | +0.009345 |
| Late direction vs Blocked | -0.000870 | [-0.007544, +0.005804] | 3/6 | -0.002145 | +0.000405 |
| Late direction vs Always direction | +0.001102 | [-0.015303, +0.017507] | 4/6 | -0.001733 | +0.003936 |
| Late direction vs Early direction | +0.001907 | [-0.010658, +0.014472] | 4/6 | -0.001435 | +0.005249 |
| Late direction vs Late strength | -0.000862 | [-0.009169, +0.007445] | 3/6 | -0.002623 | +0.000899 |
| Late direction vs Late full | -0.000496 | [-0.009803, +0.008811] | 3/6 | -0.000499 | -0.000493 |
| Late full vs Always full | +0.005382 | [-0.005597, +0.016361] | 4/6 | +0.005366 | +0.005399 |
| Late strength vs Blocked | -0.000008 | [-0.004548, +0.004531] | 4/6 | +0.000478 | -0.000494 |
| Always full vs Blocked | -0.005757 | [-0.016120, +0.004606] | 1/6 | -0.007012 | -0.004501 |
| Always full vs Original | +0.002328 | [-0.009109, +0.013764] | 2/6 | +0.000216 | +0.004439 |
| Adaptive direction vs Original | -0.006786 | [-0.016994, +0.003422] | 2/6 | -0.009860 | -0.003711 |
| Adaptive direction vs Blocked | -0.014870 | [-0.021998, -0.007742] | 0/6 | -0.017088 | -0.012652 |
| Adaptive direction vs Always direction | -0.012898 | [-0.022358, -0.003438] | 0/6 | -0.016676 | -0.009120 |
| Adaptive direction vs Late direction | -0.014000 | [-0.026297, -0.001703] | 1/6 | -0.014943 | -0.013056 |
| Blocked vs Original | +0.008084 | [-0.002873, +0.019041] | 5/6 | +0.007228 | +0.008940 |

## Individual paired differences

| Treatment vs control | 71 | 223 | 419 | 683 | 919 | 1237 |
|---|---:|---:|---:|---:|---:|---:|
| Late direction vs Original | +0.028871 | +0.002739 | +0.006086 | +0.007447 | +0.017037 | -0.018896 |
| Late direction vs Blocked | +0.006399 | -0.006624 | -0.002091 | +0.002867 | +0.003921 | -0.009694 |
| Late direction vs Always direction | +0.024568 | -0.000488 | +0.006136 | +0.000282 | +0.000350 | -0.024237 |
| Late direction vs Early direction | +0.016875 | +0.001760 | +0.007451 | -0.006836 | +0.008705 | -0.016514 |
| Late direction vs Late strength | +0.005228 | -0.002961 | -0.006261 | +0.009782 | +0.001105 | -0.012064 |
| Late direction vs Late full | +0.011490 | +0.001415 | -0.009398 | +0.006433 | -0.001577 | -0.011337 |
| Late full vs Always full | -0.004548 | +0.005903 | +0.007775 | +0.008315 | +0.022014 | -0.007165 |
| Late strength vs Blocked | +0.001171 | -0.003663 | +0.004170 | -0.006915 | +0.002817 | +0.002370 |
| Always full vs Blocked | -0.000543 | -0.013942 | -0.000468 | -0.011881 | -0.016515 | +0.008808 |
| Always full vs Original | +0.021929 | -0.004579 | +0.007709 | -0.007301 | -0.003399 | -0.000394 |
| Adaptive direction vs Original | +0.001429 | -0.000562 | -0.011904 | -0.017334 | +0.004520 | -0.016864 |
| Adaptive direction vs Blocked | -0.021042 | -0.009926 | -0.020081 | -0.021914 | -0.008596 | -0.007661 |
| Adaptive direction vs Always direction | -0.002874 | -0.003789 | -0.011853 | -0.024500 | -0.012168 | -0.022205 |
| Adaptive direction vs Late direction | -0.027441 | -0.003301 | -0.017990 | -0.024781 | -0.012517 | +0.002032 |
| Blocked vs Original | +0.022472 | +0.009363 | +0.008177 | +0.004580 | +0.013116 | -0.009202 |
