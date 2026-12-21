# Direct feedback did not reliably transfer to two small language models

The training-only shortcut improved on the original model in **4 of 12** matched comparisons. The learned connection improved on the original in **5 of 12**. Neither was a dependable upgrade. These counts describe the results across two model families, two training recipes and three seeds. They are descriptive and share data and seeds. They are not 12 independent trials.

One distinction helps explain why the [earlier KDA result](../RESULTS_200M.md) can coexist with these outcomes. A direct path can help train a model that already has the connection, while the original model still predicts better. With AdamW, the Transformer benefited from feedback through the connection on all three seeds. Yet it lost to the original Transformer on all three. One seed supplied most of the benefit over the blocked path.

Under the hybrid Muon recipe, enabling direct feedback from the start hurt both models on every seed relative to keeping the same connection with feedback blocked. This recipe also changes learning rates. The current evidence cannot identify the optimizer as the cause. The earlier 68M KDA hybrid also used Muon and benefited. Architecture, scale, sequence length, tokenization and training duration all differ here.

## The most useful lead

With Gated DeltaNet under the hybrid recipe, switching to direction-only feedback for the final third reduced loss by 0.00583 bpb on average compared with keeping feedback blocked, about 0.17%. It also beat full restoration on all three seeds. **Strength alone also beat continued blocking on all three seeds.** Direction beat strength on two seeds and the original ungated model on two. The evidence falls short of the design's consistency requirement. The direction-only rule lost to full restoration on all three Gated DeltaNet seeds with AdamW. On that recipe its near-zero mean advantage over strength combined opposite changes on Python and English.

Across all four settings, direction beat strength in two of three seeds per setting. The training-only rule's positive average for Gated DeltaNet with AdamW came from one large win and two losses. Allowing negative gate values also failed to show a consistent benefit. The clearest practical lesson is to keep separate controls for information reuse, training feedback, and the original model.

## Decision before spending more

Keep the larger run on hold. The next low-cost test should separate **when** to send feedback from **how** to send it. Pick the Gated DeltaNet with the hybrid optimizer because the late direction-only contrast looked promising here. This is a selection based on these results. Confirm it on new seeds and new documents before treating it as reliable.

Train a common detached model and an ungated reference alongside four schedules with the same learned gate. Cross full versus direction-only feedback with starting at step 1 versus starting after two thirds of training. Include a late strength-only control. Pair all arms on initialization and data, restore optimizer state for branches and record clipping and the actual first-layer weight update. Keep the existing clipping threshold for the main test. A separate sensitivity check can change it equally for all arms. Use a longer training schedule and report results separately on Python and English.

The key question is whether late direction-only feedback improves on **both** the original model and the model with feedback blocked. Beating only the blocked model would leave the practical case unresolved. Compare with early direction-only to test timing, and late full and strength-only to test the rule. Use one predeclared endpoint and include uncertainty across independent seeds before scaling. A result here would still need replication at the original KDA scale.

## What changed during training

The [design](TRANSFER_DESIGN.md) separates three questions. Does a model benefit from reusing information from its first layer? If it already does this, does sending training feedback back through that connection help? Can a model get the benefit without keeping an extra connection when it makes predictions?

- **base** uses the original model. **signed** lets each later layer add a per-token, per-head multiple of the first layer's value. The coefficient is a learned tanh starting at zero. **detached** keeps the same formula and trains the gates while blocking direct feedback to the first value through this connection. The ordinary path through the network remains intact. These last two models have identical predictions at identical weights, but their weights can diverge during training.
- **half_tanh** clamps negative gate outputs to zero. This also changes how the gate learns for negative inputs, so it cannot isolate the effect of subtracting a value. This screen used AdamW only.
- **backward** adds a training signal weighted by the cosine similarity of the current and first values. The code adds a term that is exactly zero in prediction but has a nonzero derivative. It keeps the original first-value gradient norm for the batch. There are no extra learned weights or inference operations for this route. Its predictions match the baseline at equal weights. Once trained, the two sets of weights can differ. This is a particular hand-designed feedback rule. Failure here cannot rule out every training-only method.
- **restore**, **direction** and **strength** start from a copy of the detached model and optimizer at step 192, including Adam moments and any Muon momentum. They use the remaining 96 batches of that same run. Restore sends the full direct feedback. Direction uses the full gradient's direction at the ordinary norm. Strength uses the ordinary direction at the full norm. The control is the uninterrupted detached run. Only compare these branches with each other or that control when interpreting the intervention.

The direction and strength controls operate on the first layer's value activation across a minibatch. Weight gradients, global clipping, momentum and optimizer transformations follow. Equal activation-gradient norm does not guarantee equally sized parameter updates. Clipping is common here, unlike the [earlier KDA switches](../RESULTS_200M.md). This limits direct comparisons between the studies.

## Scope and reproducibility

Two four-layer models use width 96 and four heads. The Transformer has learned absolute positions and 480,288 baseline parameters. The recurrent Gated DeltaNet has 513,648. Gating adds 1,164 parameters. All CPU runs use PyTorch 2.11.0 in FP32. We use 288 updates, four sequences of 128 bytes per update, a 32-step warmup factor times a cosine decay to 25%, and a global gradient clipping threshold of 1. AdamW uses a peak multiplier of 0.003. The hybrid recipe uses 0.015 for Muon and 0.002 for AdamW. These comparisons change the learning rates along with the optimizer. Timings from concurrent CPU jobs are unsuitable for speed claims.

The training pool decodes 64 evenly spaced slices of the prior Python and English training stream to bytes. Each seed samples the same windows across all variants and both families. The evaluation uses the first 129 bytes of each of 256 packed examples per domain from the previous 200M holdout, scoring 128 next bytes per example. This gives 65,536 scored bytes per model. The same examples appear across seeds and runs. This is reused development data. Examples from the same document can be correlated.

There are 54 runs from initialization and 36 branches, totaling 9,732,096 training byte presentations excluding four 12-step smoke checks. Six of the full runs are an exploratory [follow-up](transfer_followup.py) on the training-only Muon recipe, added after seeing the first AdamW seed. All experiments ran locally for $0 in GPU rental fees. The three seeds are the repeats within a setting. Branches share histories, and the same seeds and data recur across settings. We report each paired difference and avoid treating the runs as independent statistical replicates.

The [probe](transfer_probe.py) writes per-window losses, input signatures, parameter counts and clipping counts. Raw outputs are available for [AdamW](transfer_probe.json), [Muon with AdamW](transfer_muon.json) and the [follow-up](transfer_followup.json). From the repository root, `python3 -m paper.archive_probes.transfer_results` runs the [audit](transfer_results.py) and regenerates the tables below from these files. Adding `--check-inputs` rebuilds hashes for the data, batches and initial shared weights. Retraining requires the local pilot and holdout caches. Run `python3 -m paper.archive_probes.transfer_probe --out /tmp/adam_replay.json` and `python3 -m paper.archive_probes.transfer_probe --muon --out /tmp/muon_replay.json` with unused output paths. For the follow-up, call `paper.archive_probes.transfer_followup.run` with the Muon replay path and a new output path as pathlib objects.

## Full results

Loss is bits per byte (bpb), averaged equally across Python and English. Lower loss is better. Each Δ is the control loss minus the treatment loss, so **positive means improvement**. Domain changes average over three seeds. Clipping counts refer to updates during each arm's own training period. All comparisons use unrounded scores.

### Transformer with AdamW

| Arm | Mean bpb | 42 | 137 | 2026 | Mean steps clipped |
|---|---:|---:|---:|---:|---:|
| base | 4.037309 | 4.023609 | 4.012325 | 4.075992 | 66.3 / 288 |
| backward | 4.046078 | 4.041194 | 4.016448 | 4.080592 | 72.3 / 288 |
| signed | 4.041335 | 4.032940 | 4.012829 | 4.078235 | 59.3 / 288 |
| detached | 4.052469 | 4.034680 | 4.014897 | 4.107832 | 65.3 / 288 |
| half_tanh | 4.044277 | 4.037534 | 4.008887 | 4.086411 | 64.7 / 288 |
| restore | 4.052256 | 4.034021 | 4.015081 | 4.107665 | 9.7 / 96 |
| direction | 4.052200 | 4.034066 | 4.015028 | 4.107507 | 9.7 / 96 |
| strength | 4.052553 | 4.034639 | 4.014977 | 4.108042 | 9.0 / 96 |

| Treatment vs control | Mean Δ | Wins | 42 | 137 | 2026 | Python Δ | English Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed vs detached | +0.011135 | 3/3 | +0.001739 | +0.002068 | +0.029597 | +0.014349 | +0.007921 |
| signed vs base | -0.004026 | 0/3 | -0.009331 | -0.000504 | -0.002243 | -0.001639 | -0.006413 |
| detached vs base | -0.015161 | 0/3 | -0.011071 | -0.002572 | -0.031840 | -0.015988 | -0.014334 |
| restore vs detached | +0.000214 | 2/3 | +0.000658 | -0.000184 | +0.000167 | +0.000210 | +0.000218 |
| direction vs detached | +0.000269 | 2/3 | +0.000614 | -0.000131 | +0.000325 | +0.000315 | +0.000223 |
| strength vs detached | -0.000083 | 1/3 | +0.000041 | -0.000080 | -0.000210 | -0.000125 | -0.000042 |
| direction vs strength | +0.000352 | 2/3 | +0.000573 | -0.000051 | +0.000535 | +0.000440 | +0.000265 |
| direction vs restore | +0.000055 | 2/3 | -0.000045 | +0.000053 | +0.000158 | +0.000106 | +0.000005 |
| signed vs half_tanh | +0.002943 | 2/3 | +0.004593 | -0.003942 | +0.008176 | +0.001463 | +0.004422 |
| half_tanh vs base | -0.006969 | 1/3 | -0.013925 | +0.003438 | -0.010419 | -0.003103 | -0.010834 |
| backward vs base | -0.008769 | 0/3 | -0.017585 | -0.004123 | -0.004600 | -0.006556 | -0.010983 |

### Gated DeltaNet with AdamW

| Arm | Mean bpb | 42 | 137 | 2026 | Mean steps clipped |
|---|---:|---:|---:|---:|---:|
| base | 3.433412 | 3.459017 | 3.427227 | 3.413991 | 160.3 / 288 |
| backward | 3.427313 | 3.427259 | 3.433046 | 3.421634 | 166.7 / 288 |
| signed | 3.432005 | 3.441671 | 3.423116 | 3.431226 | 154.0 / 288 |
| detached | 3.431363 | 3.442290 | 3.439038 | 3.412760 | 163.0 / 288 |
| half_tanh | 3.435385 | 3.440191 | 3.435430 | 3.430534 | 163.0 / 288 |
| restore | 3.427200 | 3.440874 | 3.427230 | 3.413496 | 46.0 / 96 |
| direction | 3.428187 | 3.441320 | 3.428691 | 3.414549 | 41.0 / 96 |
| strength | 3.428200 | 3.444930 | 3.430151 | 3.409520 | 45.3 / 96 |

| Treatment vs control | Mean Δ | Wins | 42 | 137 | 2026 | Python Δ | English Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed vs detached | -0.000642 | 2/3 | +0.000619 | +0.015921 | -0.018466 | -0.003326 | +0.002042 |
| signed vs base | +0.001407 | 2/3 | +0.017346 | +0.004111 | -0.017236 | -0.000254 | +0.003068 |
| detached vs base | +0.002049 | 2/3 | +0.016727 | -0.011810 | +0.001231 | +0.003072 | +0.001026 |
| restore vs detached | +0.004163 | 2/3 | +0.001416 | +0.011807 | -0.000736 | -0.001761 | +0.010086 |
| direction vs detached | +0.003176 | 2/3 | +0.000971 | +0.010346 | -0.001789 | +0.000708 | +0.005644 |
| strength vs detached | +0.003163 | 2/3 | -0.002639 | +0.008887 | +0.003241 | -0.007004 | +0.013330 |
| direction vs strength | +0.000013 | 2/3 | +0.003610 | +0.001459 | -0.005030 | +0.007712 | -0.007686 |
| direction vs restore | -0.000987 | 0/3 | -0.000446 | -0.001461 | -0.001054 | +0.002469 | -0.004442 |
| signed vs half_tanh | +0.003381 | 1/3 | -0.001480 | +0.012314 | -0.000692 | +0.007984 | -0.001222 |
| half_tanh vs base | -0.001974 | 1/3 | +0.018826 | -0.008203 | -0.016543 | -0.008238 | +0.004290 |
| backward vs base | +0.006099 | 1/3 | +0.031758 | -0.005819 | -0.007643 | -0.001498 | +0.013695 |

### Transformer with MuonAdamW

| Arm | Mean bpb | 42 | 137 | 2026 | Mean steps clipped |
|---|---:|---:|---:|---:|---:|
| base | 3.879769 | 3.871830 | 3.876474 | 3.891003 | 90.7 / 288 |
| signed | 3.881595 | 3.873884 | 3.881260 | 3.889642 | 92.0 / 288 |
| detached | 3.877929 | 3.870661 | 3.874424 | 3.888704 | 94.0 / 288 |
| restore | 3.877913 | 3.870548 | 3.874573 | 3.888619 | 13.3 / 96 |
| direction | 3.877917 | 3.870565 | 3.874578 | 3.888608 | 13.3 / 96 |
| strength | 3.877927 | 3.870646 | 3.874419 | 3.888716 | 13.3 / 96 |
| backward | 3.879164 | 3.871287 | 3.875068 | 3.891137 | 90.7 / 288 |

| Treatment vs control | Mean Δ | Wins | 42 | 137 | 2026 | Python Δ | English Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed vs detached | -0.003666 | 0/3 | -0.003224 | -0.006836 | -0.000938 | -0.001936 | -0.005396 |
| signed vs base | -0.001826 | 1/3 | -0.002054 | -0.004786 | +0.001361 | -0.000635 | -0.003017 |
| detached vs base | +0.001840 | 3/3 | +0.001169 | +0.002051 | +0.002299 | +0.001301 | +0.002379 |
| restore vs detached | +0.000016 | 2/3 | +0.000113 | -0.000150 | +0.000085 | +0.000071 | -0.000039 |
| direction vs detached | +0.000012 | 2/3 | +0.000095 | -0.000154 | +0.000096 | +0.000063 | -0.000038 |
| strength vs detached | +0.000003 | 2/3 | +0.000015 | +0.000005 | -0.000012 | +0.000007 | -0.000001 |
| direction vs strength | +0.000010 | 2/3 | +0.000080 | -0.000159 | +0.000107 | +0.000056 | -0.000037 |
| direction vs restore | -0.000004 | 1/3 | -0.000017 | -0.000004 | +0.000011 | -0.000008 | +0.000001 |
| backward vs base | +0.000605 | 2/3 | +0.000543 | +0.001406 | -0.000134 | +0.001172 | +0.000038 |

### Gated DeltaNet with MuonAdamW

| Arm | Mean bpb | 42 | 137 | 2026 | Mean steps clipped |
|---|---:|---:|---:|---:|---:|
| base | 3.363655 | 3.371618 | 3.392199 | 3.327150 | 240.0 / 288 |
| signed | 3.364766 | 3.366967 | 3.382007 | 3.345323 | 230.7 / 288 |
| detached | 3.352075 | 3.354922 | 3.365423 | 3.335880 | 233.0 / 288 |
| restore | 3.352237 | 3.355530 | 3.362612 | 3.338567 | 72.3 / 96 |
| direction | 3.346246 | 3.347230 | 3.359472 | 3.332036 | 71.7 / 96 |
| strength | 3.348362 | 3.354700 | 3.357321 | 3.333064 | 73.3 / 96 |
| backward | 3.374145 | 3.370595 | 3.399203 | 3.352637 | 238.3 / 288 |

| Treatment vs control | Mean Δ | Wins | 42 | 137 | 2026 | Python Δ | English Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed vs detached | -0.012691 | 0/3 | -0.012045 | -0.016584 | -0.009443 | -0.011433 | -0.013949 |
| signed vs base | -0.001110 | 2/3 | +0.004651 | +0.010192 | -0.018174 | -0.004097 | +0.001876 |
| detached vs base | +0.011580 | 2/3 | +0.016695 | +0.026776 | -0.008730 | +0.007336 | +0.015825 |
| restore vs detached | -0.000162 | 1/3 | -0.000608 | +0.002811 | -0.002688 | -0.001354 | +0.001030 |
| direction vs detached | +0.005829 | 3/3 | +0.007692 | +0.005951 | +0.003843 | +0.006441 | +0.005217 |
| strength vs detached | +0.003713 | 3/3 | +0.000222 | +0.008102 | +0.002816 | +0.002330 | +0.005097 |
| direction vs strength | +0.002115 | 2/3 | +0.007470 | -0.002151 | +0.001027 | +0.004111 | +0.000120 |
| direction vs restore | +0.005990 | 3/3 | +0.008300 | +0.003140 | +0.006531 | +0.007794 | +0.004186 |
| backward vs base | -0.010490 | 1/3 | +0.001023 | -0.007004 | -0.025488 | -0.017604 | -0.003375 |
