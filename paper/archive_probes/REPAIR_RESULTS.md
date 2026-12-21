# Teaching one connection to compensate for another

13 December 2026 · [Protocol](REPAIR_DESIGN.md) · [Secondary check](REPAIR_SPECIFICITY.md) · [Full tables](REPAIR_TABLES.md) · [Manuscript, pages 16–18](../../output/pdf/feedback_and_value_reuse_expanded.pdf)

**The small adapter learned to imitate the intact model in every comparison. Training the identical adapter on the correct next byte gave better held-out loss in every comparison.** Both statements hold for both surviving sites on each of 16 teachers. The 32 comparisons share those teachers. Only one of the four panel-by-site tests passed the predeclared partial repair rule. None supported full replacement.

## Design

In a four-layer language model, two recurrent layers receive an extra copy of a value from the first layer. We removed one of those two inputs. The remaining layer learned from the original model’s predictions on the same prefixes. We froze everything except the adjustment being tested. Each fitted model used exactly the same weights during evaluation whether the missing input stayed absent or was restored.

The **teacher** is the original trained model with both inputs present. The **gate** repair changes how strongly each head accepts the copy. The **matrix** repair can also change the direction of the copied vector within each head. **Labels** trains exactly the same matrices using the true next byte. The held-out answer decides prediction quality. A model can imitate its teacher better without becoming a better predictor.

All comparisons name the surviving input. An early survivor means we removed the late input. We never compare models with different access to calculate the repair saving. All intervals are paired two-sided 95% Student intervals over training starts. The evaluation panels have been used in prior work.

## Main test, teacher-trained matrix

Loss saved compares the repair with the identical frozen model under the same damage. Restored cost compares them after turning both inputs back on. Residual is the remaining loss gap between the repaired damaged model and the original intact teacher. All units are bits per target byte.

| Starts | Survivor | Loss saved | Restored cost | Residual |
|---|---|---:|---:|---:|
| Replay | early | +0.001412 [-0.000029, +0.002854] | +0.001391 [+0.000287, +0.002495] | +0.005073 [+0.003030, +0.007116] |
| Replay | late | +0.002504 [-0.000375, +0.005382] | +0.000341 [-0.000903, +0.001585] | +0.005359 [+0.002471, +0.008247] |
| Fresh | early | +0.003220 [+0.000900, +0.005539] | +0.000526 [-0.002019, +0.003071] | +0.005841 [+0.003105, +0.008577] |
| Fresh | late | +0.004518 [+0.000014, +0.009022] | +0.002946 [+0.000613, +0.005279] | +0.010705 [+0.001927, +0.019483] |

A partial repair requires a positive lower bound on both loss saved and reduction in forward KL divergence from the teacher, with an upper restored cost bound below 0.010. Replacement additionally requires a residual upper bound below 0.001. The 0.010 tolerance is permissive and can exceed the damage itself. We report a 0.005 sensitivity check in the tables.

| Starts | Survivor | KL reduction | Partial | Replacement | Advantage over labels |
|---|---|---:|---|---|---:|
| Replay | early | +0.001440 [+0.000645, +0.002236] | Fail | Fail | -0.007509 [-0.009455, -0.005563] |
| Replay | late | +0.001510 [+0.000369, +0.002652] | Fail | Fail | -0.005812 [-0.007762, -0.003862] |
| Fresh | early | +0.002134 [-0.000182, +0.004449] | Fail | Fail | -0.008943 [-0.011418, -0.006468] |
| Fresh | late | +0.004627 [+0.000635, +0.008620] | Pass | Fail | -0.006016 [-0.009098, -0.002933] |

The teacher-trained matrix reduced divergence in every start, although the interval for the early survivor in the fresh group crossed zero. Both replay intervals for loss saving also crossed zero. Only the late survivor on fresh starts cleared the joint rule. That result was marginal. Its lower loss-saving bound was 0.000014 bpb, its restored-cost upper bound was 0.005279, and it failed the stricter 0.005 limit. Its remaining mean gap was 0.010705 bpb. No direction passed on both panels.

In every start and direction, the true-label matrix beat the teacher-trained matrix on loss. Its mean advantage was 0.0058–0.0089 bpb across the four comparisons. The two objectives also moved average top-choice agreement in opposite directions. Imitation raised agreement with the intact model by 0.81–1.20 percentage points, while labels lowered it by 0.55–1.29 points. The label-trained matrix improved mean next-byte accuracy by 0.15–0.20 points. These are small effects.

## Where did the gain come from?

Every adapted model matched the unmodified model’s logits exactly at all evaluated positions when its trained input was removed, with the other input either on or off. All unrelated weights remained fixed. That localizes any change in these runs to the adjusted connection. It does not show what information the model has stored or how it would react to an unknown fault.

The secondary analysis separates improvement under damage from ordinary improvement after restoration. It was added after examining two replayed starts and excludes them. The comparison uses the other six replays and all eight new starts separately. Extra saving equals damaged saving minus restored saving. A positive lower bound on extra saving alone is insufficient if the restored result deteriorates.

| Starts | Survivor | Extra saving, teacher | Extra saving, labels | Restored saving, labels |
|---|---|---:|---:|---:|
| Replay | early | +0.002916 [+0.000482, +0.005350] | +0.000712 [-0.001293, +0.002718] | +0.008300 [+0.006693, +0.009906] |
| Replay | late | +0.003293 [+0.000410, +0.006176] | +0.001607 [-0.001315, +0.004529] | +0.006319 [+0.004642, +0.007997] |
| Fresh | early | +0.003746 [-0.000104, +0.007596] | +0.001846 [-0.000315, +0.004008] | +0.010317 [+0.007689, +0.012945] |
| Fresh | late | +0.007464 [+0.001427, +0.013502] | +0.004456 [-0.000174, +0.009085] | +0.006078 [+0.003442, +0.008715] |

Label training improved predictions after restoration for all starts in this check. Its extra saving under damage had an interval crossing zero in all four comparisons. Imitation had a larger extra saving than labels in every retained pair, with all four paired difference intervals above zero. Part of that contrast reflects worse performance when the missing input returns. Only the late survivor on fresh starts passed the joint specificity rule. See the [paired differences](REPAIR_TABLES.md).

## Does practicing with a missing input matter?

We then ran an [exploratory control](REPAIR_PRACTICE.md) prompted by the early results. We recreated the same 16 teachers and verified their original training histories and per-window losses and accuracies. Each teacher provided two further label-trained matrices. We changed just one thing during those 64 updates. Both inputs stayed available. We evaluated each fitted matrix under both conditions.

The first two columns of effects compare ordinary adaptation with no repair. The final three compare the two ways of training the matrix on labels, at fixed evaluation access. Positive values in those three columns favor training under damage. Interaction is the advantage with an input missing minus the advantage with both present.

| Starts | Survivor | Ordinary saving under damage | Ordinary saving when intact | Practice advantage under damage | Practice advantage when intact | Interaction |
|---|---|---:|---:|---:|---:|---:|
| Replay | early | +0.008221 [+0.005903, +0.010538] | +0.008512 [+0.006304, +0.010720] | +0.000700 [-0.000015, +0.001416] | -0.000341 [-0.000817, +0.000136] | +0.001041 [-0.000132, +0.002214] |
| Replay | late | +0.007435 [+0.004922, +0.009948] | +0.007156 [+0.005178, +0.009134] | +0.000881 [-0.000175, +0.001936] | -0.000204 [-0.000523, +0.000116] | +0.001084 [-0.000196, +0.002365] |
| Fresh | early | +0.010982 [+0.008402, +0.013563] | +0.010751 [+0.008287, +0.013215] | +0.001181 [-0.000343, +0.002705] | -0.000434 [-0.001455, +0.000587] | +0.001615 [-0.000848, +0.004078] |
| Fresh | late | +0.007532 [+0.005509, +0.009555] | +0.007131 [+0.004947, +0.009316] | +0.003002 [+0.000250, +0.005754] | -0.001053 [-0.002780, +0.000674] | +0.004055 [-0.000115, +0.008225] |

Ordinary adaptation delivered 72–92% of the mean saving under damage across the four comparisons (ratios of group means). Practicing with one input missing improved prediction under damage in 30 of 32 pairs. Only the late survivor on fresh starts had a positive lower bound for that advantage. In both directions on every teacher, the practice advantage was greater under damage than after restoration. Despite that consistent direction, all four intervals for the mean interaction crossed zero. No setting met the joint rule. A consistent sign and an uncertain mean size can coexist when a few starts have much larger effects.

This comparison changes the inputs available during adaptation. It uses the same sixteen underlying models as the main study and supplies no independent new training starts. The controls compare two ways to fit a small adapter. We did not compare against continuing to update all model weights. [Replayed estimates](repair_practice.json) · [Fresh estimates](repair_new_practice.json) · [Control code](repair_practice.py).

## Controls and limitations

We reproduced the eight original full-model training histories and all per-window losses and accuracies from the [steering study](STEER_RESULTS.md). The previous gate-penalty runs share these starts and appear as a secondary comparison in the tables. They were trained from scratch under a different objective and did not receive extra adaptation steps. Eight additional teachers use new starts on the other evaluation panel. Both groups draw from the same training pool. Neither group provides new 68M evidence.

Each teacher used 240 MuonAdamW updates, 61,440 target bytes and 520,604 parameters. Each repair used the first 64 of those same batches again, totaling 16,384 target presentations. The target distribution was detached at temperature one. We used AdamW at 0.003 with no weight decay. Gate repair trains 388 existing parameters. The adapter adds 2,304 parameters (0.44%) across four 24 by 24 matrices. Each head receives v + vA with A initially zero. The ordinary network retains both its convolution and its sequence history.

Each start contributes equally to the estimate. Every evaluation averages 256 Python and 256 English windows of 128 targets. Predictions use only the prefix. The primary comparisons used eight paired starts in each group. The matched repair tests share each teacher. Neither the 96 repairs nor individual targets are independent training replicates. The intervals are unadjusted. This study tests repair of a known missing connection. It does not establish a speedup, natural fault tolerance or a new distillation method. See [prior work](../FEEDBACK_PRIOR_WORK.md).

## Reproduction

[Training and evaluation](repair_probe.py) · [Analysis](repair_results.py) · [Table generation](repair_tables.py) · [Tests](../../tests/test_repair.py) *(build optional offline checker locally via `python3 -m paper.archive_probes.reviewer_package`)*

From the project root with the earlier project data available, run the following. Previously completed seed groups are reused. The offline package recomputes headline statistics without the training data. It cannot independently establish logit identity from aggregated scores. That check runs during evaluation.

```sh
python3 -m paper.archive_probes.repair_probe 0
python3 -m paper.archive_probes.repair_probe 1
python3 -m paper.archive_probes.repair_probe 0 --repeat
python3 -m paper.archive_probes.repair_probe 1 --repeat
python3 -m paper.archive_probes.repair_results
python3 -m paper.archive_probes.repair_practice 0
python3 -m paper.archive_probes.repair_practice 1
python3 -m paper.archive_probes.repair_practice 0 --repeat
python3 -m paper.archive_probes.repair_practice 1 --repeat
python3 -m paper.archive_probes.repair_practice
python3 -m paper.archive_probes.repair_tables
python3 -m pytest -q tests/test_repair.py
```
