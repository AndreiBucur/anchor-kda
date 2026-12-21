# Does replaying recent examples improve recovery?

13 December 2026 · [Protocol](REPLAY_DESIGN.md) · [Site, domain and start tables](REPLAY_TABLES.md) · [Paper, pages 20–21](../../output/pdf/feedback_and_value_reuse_expanded.pdf)

**At step 960, all eight models recovered less with the last 64 batches than with the first 64. The mean loss saving fell by 0.00128 bits per byte, about 10% of the original repair gain.** Ordinary training also lost ground. With the texts fixed across checkpoints, the change in relative repair benefit was close to zero and its interval included both signs.

## Experiment

The [earlier comparison](REPAIR_AGE_RESULTS.md) found a larger gap after repair at step 960 than at step 240. All adapters in that study learned on the first 64 training batches. Here we change only which 64 already-seen batches each adapter replays. We reuse the original first-block fits and verify the original held-out loss for every unmodified model at both checkpoints. No model receives a later training batch than its own checkpoint.

We removed one of the two inputs that carry a shared value to different layers. With the backbone frozen, each small matrix learned on correct next bytes either with the other input missing (repair) or with both present (ordinary). The two versions used identical examples in identical order. Each matrix had 2,304 parameters and received 64 AdamW updates at 0.003 with no weight decay. Each update had two sequences of 128 targets. The 96 new fits use eight existing models, two sites, two ways to train and three checkpoint and replay combinations. There are no independent new teachers or evaluation panels.

## Main test

Compare the last 64 batches with the first 64 at step 960. Savings are reductions in held-out loss relative to the same frozen model with the same input missing. The remaining gap compares the repaired model under damage with its intact teacher. All units are bits per target byte. We average 256 Python and 256 English windows equally, then average the two sites within each start. The intervals are paired two-sided 95% Student intervals over eight training starts without multiplicity adjustment.

| Checkpoint and replay | Ordinary saving | Repair saving | Remaining gap |
|---|---:|---:|---:|
| Step 240, batches 1–64 | +0.009257 [+0.007122, +0.011393] | +0.011349 [+0.008736, +0.013961] | +0.000793 [-0.004312, +0.005899] |
| Step 240, batches 177–240 | +0.009363 [+0.007067, +0.011660] | +0.011387 [+0.008764, +0.014009] | +0.000755 [-0.004535, +0.006046] |
| Step 960, batches 1–64 | +0.009929 [+0.007983, +0.011875] | +0.012855 [+0.010469, +0.015240] | +0.016625 [+0.008925, +0.024326] |
| Step 960, batches 177–240 | +0.009984 [+0.008363, +0.011605] | +0.012882 [+0.010434, +0.015331] | +0.016597 [+0.009197, +0.023998] |
| Step 960, batches 897–960 | +0.008357 [+0.006713, +0.010001] | +0.011574 [+0.009198, +0.013949] | +0.017906 [+0.010286, +0.025527] |

| Change relative to first block | Repair saving | Ordinary saving | Extra benefit beyond ordinary training |
|---|---:|---:|---:|
| Primary comparison, latest minus first at 960 | -0.001281 [-0.001642, -0.000921] | -0.001572 [-0.002357, -0.000787] | +0.000291 [-0.000246, +0.000828] |
| Batches 177–240 minus first at 240 | +0.000038 [-0.000212, +0.000287] | +0.000106 [-0.000323, +0.000535] | -0.000068 [-0.000464, +0.000327] |
| Batches 177–240 minus first at 960 | +0.000028 [-0.000491, +0.000547] | +0.000055 [-0.000526, +0.000636] | -0.000027 [-0.000396, +0.000342] |
| Same-text comparison, earlier contrast minus later contrast | +0.000010 [-0.000494, +0.000515] | +0.000051 [-0.000635, +0.000738] | -0.000041 [-0.000369, +0.000286] |

The final row subtracts the third row from the second. It compares the same two sets of texts at both checkpoints. Positive values mean that the relative advantage of batches 177–240 was larger at step 240.

## What was specific to the missing input?

Practice advantage is the saving from training with the other input removed versus training with both. Interaction subtracts the practice advantage when both inputs are restored from the advantage with one missing. Positive restored cost means that the repaired model under normal operation is worse than the original intact teacher. Changes subtract two estimates **within** the same start.

| Condition or change | Practice advantage under damage | Practice advantage after restoration | Interaction | Restored cost |
|---|---:|---:|---:|---:|
| Step 240, batches 1–64 | +0.002092 [+0.000673, +0.003510] | -0.000743 [-0.001676, +0.000189] | +0.002835 [+0.000627, +0.005043] | -0.008198 [-0.010451, -0.005944] |
| Step 240, batches 177–240 | +0.002023 [+0.000528, +0.003518] | -0.000863 [-0.001728, +0.000002] | +0.002886 [+0.000657, +0.005115] | -0.007988 [-0.010268, -0.005708] |
| Step 960, batches 1–64 | +0.002926 [+0.001683, +0.004168] | -0.001031 [-0.001760, -0.000302] | +0.003956 [+0.002313, +0.005599] | -0.008770 [-0.010661, -0.006879] |
| Step 960, batches 177–240 | +0.002898 [+0.001580, +0.004217] | -0.001166 [-0.001705, -0.000627] | +0.004065 [+0.002458, +0.005671] | -0.008488 [-0.010477, -0.006498] |
| Step 960, batches 897–960 | +0.003216 [+0.001698, +0.004735] | -0.001116 [-0.001645, -0.000588] | +0.004333 [+0.002596, +0.006070] | -0.007134 [-0.009133, -0.005134] |
| Primary comparison, latest minus first at 960 | +0.000291 [-0.000246, +0.000828] | -0.000086 [-0.000412, +0.000241] | +0.000377 [+0.000131, +0.000622] | +0.001636 [+0.001425, +0.001847] |
| Batches 177–240 minus first at 240 | -0.000068 [-0.000464, +0.000327] | -0.000119 [-0.000324, +0.000085] | +0.000051 [-0.000291, +0.000393] | +0.000210 [-0.000179, +0.000598] |
| Batches 177–240 minus first at 960 | -0.000027 [-0.000396, +0.000342] | -0.000135 [-0.000412, +0.000141] | +0.000108 [-0.000091, +0.000307] | +0.000282 [-0.000332, +0.000896] |
| Same-text comparison, earlier contrast minus later contrast | -0.000041 [-0.000369, +0.000286] | +0.000016 [-0.000215, +0.000247] | -0.000057 [-0.000393, +0.000278] | -0.000072 [-0.000772, +0.000627] |

The primary recent-minus-first difference was −0.001281 bpb (95% interval −0.001642 to −0.000921). Both blocks improved over doing nothing. The recent block left a larger gap. Each site showed a negative mean difference with an interval below zero. Python showed a clearer drop than English, whose interval included zero.

Ordinary training also lost 0.001572 bpb of its benefit when it used the recent block. The change in practice advantage was +0.000291 [−0.000246, +0.000828]. The interaction increased by +0.000377 [+0.000131, +0.000622], but a larger relative advantage can arise when the comparator deteriorates. The joint rule for a repair-specific benefit failed. The later models still improved when practicing with an input missing compared with ordinary training on the same examples.

Replaying batches 177–240 instead of 1–64 changed repair savings by +0.000038 at step 240 and +0.000028 at step 960. The same-text difference was +0.000010 [−0.000494, +0.000515]. These data do not establish that older examples are generally better for repair.

| Decision under the recorded rules | Result |
|---|---|
| Recent examples improve repair at step 960, lower bound above zero | No |
| Recent examples worsen repair at step 960, upper bound below zero | Yes |
| Specific recency benefit, positive lower bounds for repair change, extra benefit and interaction change | No |
| Negligible remaining gap at 960 with latest batches, upper bound below 0.001 | No |

Within each block, the earlier practice rule requires positive lower bounds for repair saving, practice advantage under damage and interaction, plus a restored cost upper bound below 0.010. The blocks clearing that rule were Step 240, batches 1–64, Step 240, batches 177–240, Step 960, batches 1–64, Step 960, batches 177–240, Step 960, batches 897–960. This checks whether practicing under damage helps for a particular choice of examples. It does not show that changing examples helps.

## Did the models already predict some training examples better?

| Replay block or change | Frozen loss, intact | Frozen loss, one input missing |
|---|---:|---:|
| Step 240, batches 1–64 | +3.458955 [+3.437903, +3.480007] | +3.469688 [+3.450726, +3.488650] |
| Step 240, batches 177–240 | +3.336708 [+3.298920, +3.374496] | +3.350044 [+3.313385, +3.386702] |
| Step 960, batches 1–64 | +2.972115 [+2.942681, +3.001549] | +3.000643 [+2.973189, +3.028097] |
| Step 960, batches 177–240 | +2.953732 [+2.908447, +2.999016] | +2.984862 [+2.940897, +3.028828] |
| Step 960, batches 897–960 | +2.691888 [+2.647949, +2.735827] | +2.730360 [+2.688828, +2.771892] |
| Primary comparison, latest minus first at 960 | -0.280227 [-0.313366, -0.247088] | -0.270284 [-0.302879, -0.237688] |
| Batches 177–240 minus first at 240 | -0.122248 [-0.155308, -0.089187] | -0.119644 [-0.153149, -0.086140] |
| Batches 177–240 minus first at 960 | -0.018383 [-0.072108, +0.035342] | -0.015781 [-0.070026, +0.038465] |
| Same-text comparison, earlier contrast minus later contrast | -0.103864 [-0.131670, -0.076059] | -0.103864 [-0.131742, -0.075985] |

At step 960 the intact models predicted the newest examples better by 0.280227 bpb on average. This in-sample advantage coexisted with less improvement on separate evaluation data. It is not a measure of how much a model learned from the subsequent 64 adapter updates.

These diagnostics use the training examples themselves before adapter fitting. Held-out scores above use separate windows. Batch content and recency can change together. The same-text comparison fixes both sets of examples but changes the checkpoint. Sampling with replacement may also repeat content. These results cannot establish a general law of recency, or predict repair at larger scales.

## Cross-check on identical text

This [exploratory control](REPLAY_CONTENT.md) was prompted by the first four later models. Each intact model scored the same examples as all seven other models at the same age. A model's own advantage is the other models’ average loss minus its own loss on that training block. This holds the text constant. The same models also appear as controls for each other. We report descriptive ranges obtained by removing one entire trajectory at a time from both sides.

| Block or difference | Own model | Other models | Own advantage | Seven-model range of advantage | Exact matches in other streams |
|---|---:|---:|---:|---:|---:|
| Step 240, batches 1–64 | +3.458955 | +3.471006 | +0.012051 | +0.009762 to +0.013714 | 1 / 7168 |
| Step 240, batches 177–240 | +3.336708 | +3.483781 | +0.147073 | +0.143295 to +0.149757 | 2 / 7168 |
| Step 960, batches 1–64 | +2.972115 | +2.973070 | +0.000955 | -0.001067 to +0.001914 | 1 / 7168 |
| Step 960, batches 177–240 | +2.953732 | +2.983735 | +0.030003 | +0.028243 to +0.032399 | 3 / 7168 |
| Step 960, batches 897–960 | +2.691888 | +2.979662 | +0.287774 | +0.285529 to +0.291715 | 2 / 7168 |
| Primary comparison, latest minus first at 960 | -0.280227 | +0.006592 | +0.286819 | +0.283614 to +0.290294 | – |
| Batches 177–240 minus first at 240 | -0.122248 | +0.012775 | +0.135023 | +0.131644 to +0.137370 | – |
| Batches 177–240 minus first at 960 | -0.018383 | +0.010665 | +0.029048 | +0.026767 to +0.031101 | – |
| Same-text comparison, earlier contrast minus later contrast | -0.103864 | +0.002110 | +0.105974 | +0.102333 to +0.109744 | – |

At step 960 the model that saw a recent block had a 0.287774 bpb advantage over its peers on that block, compared with 0.000955 on the first block. The peers’ own average loss was slightly higher on recent blocks, by 0.006592. Across checkpoints, the relative advantage on the same batches 177–240 versus 1–64 fell by 0.105974 bpb. Omitting any one trajectory kept that drop between 0.102333 and 0.109744. The strong change in prediction on previously seen examples had no clear counterpart in the relative repair savings on held-out text.

Exact matches count full 129-byte windows present in another model’s sampled batches through the corresponding step, counting each source and evaluator pairing. Partial matches and overlapping fragments can remain. The same-text comparison measures performance on already-seen examples. It does not show generalization to new text or identify a memory mechanism. [Control code](replay_content.py) · [Full comparison](replay_content_summary.json).

## Relation to prior work

[Kim et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f8f3250f3f31387906e49aec41602f36-Abstract-Conference.html) study the concentration of reliance on internal memory sources. [Jagielski et al.](https://arxiv.org/abs/2207.00099) study forgetting of examples. Our narrower question is whether choosing different previously seen batches changes the value of training under a known missing connection. See the [literature notes](../FEEDBACK_PRIOR_WORK.md).

## Reproduction and audit

[Training and scoring](replay_probe.py) · [Analysis](replay_results.py) · [Individual estimates](replay_summary.json) · [Tests](../../tests/test_replay.py) *(build optional offline package locally via `python3 -m paper.archive_probes.reviewer_package`)*

Run from the repository root with the step-240 and step-960 checkpoint cache and data available. Completed groups are reused. The offline checker reconstructs the comparisons from saved losses, without checkpoint files, external packages or training data.

```sh
for i in 0 1 2 3; do python3 -m paper.archive_probes.replay_probe "$i"; done
python3 -m paper.archive_probes.replay_results
python3 -m paper.archive_probes.replay_content 0
python3 -m paper.archive_probes.replay_content 1
python3 -m paper.archive_probes.replay_content
python3 -m pytest -q tests/test_replay.py
```

All checkpoint hashes were checked on load. The frozen losses for each of the 512 windows matched the earlier archives with both inputs present and after either one was removed. Disabling the adapted input also restored the corresponding original logits on a diagnostic batch of eight windows. Two preliminary checks stopped before the first optimizer update. We flattened the replay windows for scoring and used gradient-free evaluation that permits later training with cached masks. No outcome or decision rule changed.
