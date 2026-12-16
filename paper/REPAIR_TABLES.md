# Frozen model repair estimates

[Study](REPAIR_RESULTS.md) · [Design](REPAIR_DESIGN.md)

Each site is the recipient still available. Early means that the late input was removed, and conversely. Each start contributes an equal-weight average of Python and English. Loss and forward KL divergence use bits per target byte. Rates use percentage points. All intervals are paired two-sided 95% Student intervals over eight starts. No multiplicity adjustment.

## Replayed starts

[Estimates](repair_summary.json) · [Worker 0](repair_0.json) · [Worker 1](repair_1.json)

Intact teacher loss 3.567349. Both copies removed 3.582774. All repairs give the same both-cut logits as the original model.

| Site | Training | Loss at matched access | Loss saved | Remaining cost vs intact teacher | Restored cost |
|---|---|---:|---:|---:|---:|
| Early | No repair | 3.573834 | – | +0.006485 [+0.003140, +0.009830] | – |
| Early | Matrix, teacher | 3.572422 | +0.001412 [-0.000029, +0.002854] | +0.005073 [+0.003030, +0.007116] | +0.001391 [+0.000287, +0.002495] |
| Early | Gate, teacher | 3.573466 | +0.000367 [-0.000565, +0.001300] | +0.006118 [+0.003676, +0.008559] | +0.000804 [+0.000372, +0.001236] |
| Early | Matrix, labels | 3.564913 | +0.008921 [+0.006140, +0.011702] | -0.002436 [-0.004663, -0.000209] | -0.008171 [-0.010159, -0.006184] |
| Late | No repair | 3.575211 | – | +0.007862 [+0.002378, +0.013347] | – |
| Late | Matrix, teacher | 3.572708 | +0.002504 [-0.000375, +0.005382] | +0.005359 [+0.002471, +0.008247] | +0.000341 [-0.000903, +0.001585] |
| Late | Gate, teacher | 3.574400 | +0.000811 [-0.000057, +0.001679] | +0.007052 [+0.002312, +0.011791] | +0.000108 [-0.000281, +0.000496] |
| Late | Matrix, labels | 3.566896 | +0.008315 [+0.005059, +0.011572] | -0.000453 [-0.004318, +0.003412] | -0.006952 [-0.008939, -0.004966] |

The restored cost is measured after returning the other copy, without undoing the repair. To check for partial repair, require a positive lower bound for loss saved and divergence reduction, and an upper restored-cost bound below 0.010. Full replacement adds a residual cost bound below 0.001.

| Site | Method | Closer | Better loss | Within 0.010 | Within 0.005 | Partial | Replacement | Beats labels |
|---|---|---|---|---|---|---|---|---|
| Early | Matrix, teacher | Yes | No | Yes | Yes | No | No | No |
| Early | Gate, teacher | Yes | No | Yes | Yes | No | No | No |
| Early | Matrix, labels | No | Yes | Yes | Yes | No | No | – |
| Late | Matrix, teacher | Yes | No | Yes | Yes | No | No | No |
| Late | Gate, teacher | Yes | No | Yes | Yes | No | No | No |
| Late | Matrix, labels | No | Yes | Yes | Yes | No | No | – |

### How closely did the model match the intact teacher?

| Site | Method | Forward KL before | Forward KL after | Reduction, paired interval | Higher agreement (pp) | Accuracy gain (pp) |
|---|---|---:|---:|---:|---:|---:|
| Early | Matrix, teacher | 0.003800 | 0.002360 | +0.001440 [+0.000645, +0.002236] | +0.915527 [+0.732602, +1.098452] | +0.027275 [-0.013406, +0.067956] |
| Early | Gate, teacher | 0.003800 | 0.003265 | +0.000535 [+0.000129, +0.000941] | +0.232124 [+0.074997, +0.389252] | +0.010681 [-0.004444, +0.025806] |
| Early | Matrix, labels | 0.003800 | 0.005232 | -0.001431 [-0.002225, -0.000638] | -0.908661 [-1.436450, -0.380871] | +0.183296 [+0.124345, +0.242247] |
| Late | Matrix, teacher | 0.004246 | 0.002736 | +0.001510 [+0.000369, +0.002652] | +0.804710 [+0.657469, +0.951952] | +0.040627 [-0.013590, +0.094843] |
| Late | Gate, teacher | 0.004246 | 0.003773 | +0.000473 [+0.000095, +0.000851] | +0.200844 [+0.091321, +0.310367] | +0.009918 [-0.016234, +0.036070] |
| Late | Matrix, labels | 0.004246 | 0.004970 | -0.000724 [-0.001651, +0.000203] | -0.809669 [-1.311861, -0.307478] | +0.148201 [+0.069202, +0.227199] |

### Direct method comparisons

Positive values favor the teacher-trained matrix. The gate penalty comparator was trained from scratch in the earlier study and only exists for the replayed starts.

| Site | Against labels | Labels wins | Against gate | Against earlier suppression |
|---|---:|---:|---:|---:|
| Early | -0.007509 [-0.009455, -0.005563] | 8/8 | +0.001045 [+0.000337, +0.001753] | +0.002346 [-0.001487, +0.006178] |
| Late | -0.005812 [-0.007762, -0.003862] | 8/8 | +0.001693 [-0.000376, +0.003761] | +0.000785 [-0.008723, +0.010293] |

### Domain and start sensitivity

The last column reports the range of seven-start means obtained by dropping one start at a time. This exploratory range is separate from the confidence interval.

| Site | Method | Python loss saving | English loss saving | Wins | Median | Seven-start range |
|---|---|---:|---:|---:|---:|---:|
| Early | Matrix, teacher | +0.001320 [-0.000037, +0.002677] | +0.001505 [-0.001741, +0.004751] | 6/8 | +0.001001 | +0.000987 to +0.001658 |
| Early | Gate, teacher | +0.000316 [-0.000195, +0.000827] | +0.000419 [-0.001235, +0.002073] | 4/8 | -0.000004 | +0.000063 to +0.000524 |
| Early | Matrix, labels | +0.007678 [+0.004241, +0.011116] | +0.010164 [+0.007552, +0.012776] | 8/8 | +0.008605 | +0.008103 to +0.009539 |
| Late | Matrix, teacher | +0.002494 [-0.001045, +0.006034] | +0.002513 [-0.000089, +0.005114] | 7/8 | +0.001654 | +0.001342 to +0.002954 |
| Late | Gate, teacher | +0.000908 [-0.000065, +0.001881] | +0.000714 [-0.000259, +0.001687] | 7/8 | +0.000705 | +0.000472 to +0.000968 |
| Late | Matrix, labels | +0.007569 [+0.002575, +0.012564] | +0.009062 [+0.006193, +0.011931] | 8/8 | +0.006789 | +0.007259 to +0.008838 |

### Early remaining, per-start effects

| Start | Matrix saving | Gate saving | Labels saving | Matrix KL reduction | Matrix residual | Matrix restored cost |
|---|---:|---:|---:|---:|---:|---:|
| 3163 | +0.001421 | +0.001062 | +0.004598 | +0.001175 | +0.005733 | +0.000636 |
| 3229 | +0.003058 | +0.001158 | +0.012697 | +0.001663 | +0.007334 | -0.000186 |
| 3301 | +0.000581 | -0.000075 | +0.007717 | +0.001453 | +0.005053 | +0.002196 |
| 3373 | +0.004392 | +0.002498 | +0.014650 | +0.003626 | +0.009720 | +0.003069 |
| 3449 | +0.002370 | +0.000068 | +0.008699 | +0.001079 | +0.003226 | -0.000368 |
| 3517 | -0.000307 | -0.000519 | +0.008737 | +0.001239 | +0.003574 | +0.002994 |
| 3581 | +0.000031 | -0.000729 | +0.008512 | +0.000653 | +0.002688 | +0.001284 |
| 3659 | -0.000248 | -0.000523 | +0.005759 | +0.000635 | +0.003253 | +0.001501 |

### Late remaining, per-start effects

| Start | Matrix saving | Gate saving | Labels saving | Matrix KL reduction | Matrix residual | Matrix restored cost |
|---|---:|---:|---:|---:|---:|---:|
| 3163 | +0.001661 | +0.000763 | +0.006385 | +0.000486 | +0.001323 | -0.000667 |
| 3229 | +0.002062 | +0.000417 | +0.012581 | +0.001036 | +0.003642 | -0.000054 |
| 3301 | +0.000815 | -0.000287 | +0.006073 | +0.001344 | +0.005784 | +0.001763 |
| 3373 | +0.010638 | +0.003186 | +0.015714 | +0.004651 | +0.012453 | -0.002069 |
| 3449 | -0.000652 | +0.000097 | +0.007193 | +0.000574 | +0.003618 | +0.001767 |
| 3517 | +0.002858 | +0.000875 | +0.008722 | +0.001152 | +0.004858 | -0.000715 |
| 3581 | +0.001647 | +0.000647 | +0.005201 | +0.002074 | +0.007877 | +0.002159 |
| 3659 | +0.001000 | +0.000788 | +0.004654 | +0.000763 | +0.003317 | +0.000545 |

### Is the gain specific to the missing input?

Secondary check on starts 3301, 3373, 3449, 3517, 3581, 3659. Positive savings mean better prediction. Extra saving subtracts the gain after restoration. These intervals use the listed starts only.

| Site | Method | Damaged saving | Restored saving | Extra saving | Pass |
|---|---|---:|---:|---:|---|
| Early | Matrix, teacher | +0.001137 [-0.000835, +0.003108] | -0.001779 [-0.003127, -0.000432] | +0.002916 [+0.000482, +0.005350] | No |
| Early | Gate, teacher | +0.000120 [-0.001143, +0.001383] | -0.001050 [-0.001347, -0.000753] | +0.001170 [-0.000066, +0.002405] | No |
| Early | Matrix, labels | +0.009012 [+0.005883, +0.012142] | +0.008300 [+0.006693, +0.009906] | +0.000712 [-0.001293, +0.002718] | No |
| Late | Matrix, teacher | +0.002718 [-0.001528, +0.006963] | -0.000575 [-0.002331, +0.001181] | +0.003293 [+0.000410, +0.006176] | No |
| Late | Gate, teacher | +0.000884 [-0.000388, +0.002157] | -0.000127 [-0.000633, +0.000379] | +0.001011 [+0.000050, +0.001973] | No |
| Late | Matrix, labels | +0.007926 [+0.003641, +0.012212] | +0.006319 [+0.004642, +0.007997] | +0.001607 [-0.001315, +0.004529] | No |

Difference in extra saving for the matrix, teacher minus labels.

- Early remaining, +0.002204 [+0.001388, +0.003019]
- Late remaining, +0.001685 [+0.000688, +0.002683]

### Training with both inputs present

[Exploratory design](REPAIR_PRACTICE.md) · [Estimates](repair_practice.json) · [Control 0](repair_intact_0.json) · [Control 1](repair_intact_1.json)

Ordinary saving compares the intact-trained adapter with no update. Practice advantage compares training with the other input missing to ordinary adaptation. Interaction subtracts the advantage after restoration from the advantage with the other input missing. The final column is the range of means after omitting one start at a time.

| Site | Contrast | Paired mean and interval | Python | English | Positive | Seven-start range |
|---|---|---:|---:|---:|---:|---:|
| Early | Ordinary saving under damage | +0.008221 [+0.005903, +0.010538] | +0.007174 [+0.003550, +0.010797] | +0.009268 [+0.007480, +0.011056] | 8/8 | +0.007643 to +0.008791 |
| Early | Ordinary saving when intact | +0.008512 [+0.006304, +0.010720] | +0.007336 [+0.003861, +0.010811] | +0.009689 [+0.007651, +0.011726] | 8/8 | +0.008032 to +0.009143 |
| Early | Practice advantage under damage | +0.000700 [-0.000015, +0.001416] | +0.000505 [+0.000174, +0.000836] | +0.000896 [-0.000568, +0.002360] | 8/8 | +0.000408 to +0.000789 |
| Early | Practice advantage when intact | -0.000341 [-0.000817, +0.000136] | -0.000192 [-0.000997, +0.000612] | -0.000489 [-0.000841, -0.000137] | 1/8 | -0.000395 to -0.000143 |
| Early | Interaction | +0.001041 [-0.000132, +0.002214] | +0.000697 [-0.000011, +0.001406] | +0.001385 [-0.000255, +0.003025] | 8/8 | +0.000552 to +0.001141 |
| Late | Ordinary saving under damage | +0.007435 [+0.004922, +0.009948] | +0.006797 [+0.002355, +0.011239] | +0.008072 [+0.006088, +0.010057] | 8/8 | +0.006796 to +0.007900 |
| Late | Ordinary saving when intact | +0.007156 [+0.005178, +0.009134] | +0.006315 [+0.002390, +0.010240] | +0.007997 [+0.006623, +0.009371] | 8/8 | +0.006508 to +0.007521 |
| Late | Practice advantage under damage | +0.000881 [-0.000175, +0.001936] | +0.000772 [-0.000189, +0.001732] | +0.000989 [-0.000286, +0.002265] | 7/8 | +0.000445 to +0.001011 |
| Late | Practice advantage when intact | -0.000204 [-0.000523, +0.000116] | +0.000081 [-0.000357, +0.000519] | -0.000489 [-0.001145, +0.000167] | 4/8 | -0.000264 to -0.000109 |
| Late | Interaction | +0.001084 [-0.000196, +0.002365] | +0.000691 [-0.000039, +0.001420] | +0.001478 [-0.000357, +0.003314] | 8/8 | +0.000555 to +0.001206 |

## Fresh starts

[Estimates](repair_new_summary.json) · [Worker 0](repair_new_0.json) · [Worker 1](repair_new_1.json)

Intact teacher loss 3.565479. Both copies removed 3.590146. All repairs give the same both-cut logits as the original model.

| Site | Training | Loss at matched access | Loss saved | Remaining cost vs intact teacher | Restored cost |
|---|---|---:|---:|---:|---:|
| Early | No repair | 3.574540 | – | +0.009061 [+0.004252, +0.013870] | – |
| Early | Matrix, teacher | 3.571320 | +0.003220 [+0.000900, +0.005539] | +0.005841 [+0.003105, +0.008577] | +0.000526 [-0.002019, +0.003071] |
| Early | Gate, teacher | 3.573516 | +0.001024 [+0.000471, +0.001576] | +0.008037 [+0.003609, +0.012465] | +0.000464 [-0.001135, +0.002064] |
| Early | Matrix, labels | 3.562377 | +0.012163 [+0.009167, +0.015159] | -0.003102 [-0.006831, +0.000627] | -0.010317 [-0.012945, -0.007689] |
| Late | No repair | 3.580702 | – | +0.015223 [+0.002332, +0.028114] | – |
| Late | Matrix, teacher | 3.576184 | +0.004518 [+0.000014, +0.009022] | +0.010705 [+0.001927, +0.019483] | +0.002946 [+0.000613, +0.005279] |
| Late | Gate, teacher | 3.578585 | +0.002117 [-0.000565, +0.004798] | +0.013106 [+0.002551, +0.023662] | +0.001244 [+0.000061, +0.002427] |
| Late | Matrix, labels | 3.570168 | +0.010534 [+0.007069, +0.013999] | +0.004689 [-0.006227, +0.015604] | -0.006078 [-0.008715, -0.003442] |

The restored cost is measured after returning the other copy, without undoing the repair. To check for partial repair, require a positive lower bound for loss saved and divergence reduction, and an upper restored-cost bound below 0.010. Full replacement adds a residual cost bound below 0.001.

| Site | Method | Closer | Better loss | Within 0.010 | Within 0.005 | Partial | Replacement | Beats labels |
|---|---|---|---|---|---|---|---|---|
| Early | Matrix, teacher | No | Yes | Yes | Yes | No | No | No |
| Early | Gate, teacher | No | Yes | Yes | Yes | No | No | No |
| Early | Matrix, labels | No | Yes | Yes | Yes | No | No | – |
| Late | Matrix, teacher | Yes | Yes | Yes | No | Yes | No | No |
| Late | Gate, teacher | No | No | Yes | Yes | No | No | No |
| Late | Matrix, labels | No | Yes | Yes | Yes | No | No | – |

### How closely did the model match the intact teacher?

| Site | Method | Forward KL before | Forward KL after | Reduction, paired interval | Higher agreement (pp) | Accuracy gain (pp) |
|---|---|---:|---:|---:|---:|---:|
| Early | Matrix, teacher | 0.004679 | 0.002545 | +0.002134 [-0.000182, +0.004449] | +1.137733 [+0.597114, +1.678353] | +0.048447 [-0.034357, +0.131251] |
| Early | Gate, teacher | 0.004679 | 0.003935 | +0.000744 [-0.000251, +0.001738] | +0.222588 [+0.086733, +0.358442] | +0.021172 [-0.005695, +0.048038] |
| Early | Matrix, labels | 0.004679 | 0.006440 | -0.001761 [-0.004218, +0.000696] | -1.291847 [-1.991716, -0.591978] | +0.204086 [+0.149126, +0.259047] |
| Late | Matrix, teacher | 0.012197 | 0.007570 | +0.004627 [+0.000635, +0.008620] | +1.196098 [+0.789640, +1.602557] | +0.071716 [-0.050089, +0.193522] |
| Late | Gate, teacher | 0.012197 | 0.010089 | +0.002108 [-0.000165, +0.004380] | +0.334740 [+0.115091, +0.554388] | +0.022507 [-0.051182, +0.096195] |
| Late | Matrix, labels | 0.012197 | 0.011034 | +0.001163 [-0.002752, +0.005077] | -0.554466 [-1.405298, +0.296365] | +0.172806 [+0.063428, +0.282184] |

### Direct method comparisons

Positive values favor the teacher-trained matrix. The gate penalty comparator was trained from scratch in the earlier study and only exists for the replayed starts.

| Site | Against labels | Labels wins | Against gate | Against earlier suppression |
|---|---:|---:|---:|---:|
| Early | -0.008943 [-0.011418, -0.006468] | 8/8 | +0.002196 [+0.000142, +0.004250] | – |
| Late | -0.006016 [-0.009098, -0.002933] | 8/8 | +0.002402 [+0.000482, +0.004321] | – |

### Domain and start sensitivity

The last column reports the range of seven-start means obtained by dropping one start at a time. This exploratory range is separate from the confidence interval.

| Site | Method | Python loss saving | English loss saving | Wins | Median | Seven-start range |
|---|---|---:|---:|---:|---:|---:|
| Early | Matrix, teacher | +0.002739 [+0.000071, +0.005408] | +0.003700 [-0.000199, +0.007600] | 7/8 | +0.003242 | +0.002514 to +0.003748 |
| Early | Gate, teacher | +0.000951 [+0.000069, +0.001832] | +0.001096 [+0.000229, +0.001964] | 7/8 | +0.001314 | +0.000928 to +0.001170 |
| Early | Matrix, labels | +0.009177 [+0.004634, +0.013719] | +0.015150 [+0.012373, +0.017926] | 8/8 | +0.010721 | +0.011345 to +0.012715 |
| Late | Matrix, teacher | +0.004537 [-0.002693, +0.011768] | +0.004500 [-0.001447, +0.010446] | 7/8 | +0.001179 | +0.003412 to +0.005211 |
| Late | Gate, teacher | +0.002308 [-0.001613, +0.006228] | +0.001926 [-0.001768, +0.005620] | 5/8 | +0.000621 | +0.001396 to +0.002534 |
| Late | Matrix, labels | +0.009538 [+0.005180, +0.013896] | +0.011530 [+0.006216, +0.016845] | 8/8 | +0.010929 | +0.009609 to +0.011427 |

### Early remaining, per-start effects

| Start | Matrix saving | Gate saving | Labels saving | Matrix KL reduction | Matrix residual | Matrix restored cost |
|---|---:|---:|---:|---:|---:|---:|
| 4327 | -0.000478 | +0.000365 | +0.009219 | +0.000541 | +0.001203 | +0.001593 |
| 4391 | +0.004007 | +0.001693 | +0.010463 | +0.001684 | +0.009451 | -0.000550 |
| 4481 | +0.000105 | +0.001184 | +0.010979 | +0.001586 | +0.005233 | +0.002279 |
| 4549 | +0.002341 | -0.000001 | +0.008301 | +0.000611 | +0.002123 | -0.001204 |
| 4621 | +0.005085 | +0.001582 | +0.017890 | +0.001395 | +0.007237 | -0.002509 |
| 4703 | +0.008158 | +0.001445 | +0.015870 | +0.008908 | +0.010713 | +0.006823 |
| 4783 | +0.002477 | +0.000412 | +0.015071 | +0.001328 | +0.005628 | -0.000042 |
| 4861 | +0.004063 | +0.001509 | +0.009512 | +0.001017 | +0.005142 | -0.002181 |

### Late remaining, per-start effects

| Start | Matrix saving | Gate saving | Labels saving | Matrix KL reduction | Matrix residual | Matrix restored cost |
|---|---:|---:|---:|---:|---:|---:|
| 4327 | +0.012261 | +0.005969 | +0.013031 | +0.011435 | +0.033833 | +0.001329 |
| 4391 | +0.012082 | +0.007159 | +0.017011 | +0.012185 | +0.015497 | +0.009321 |
| 4481 | -0.000331 | -0.000805 | +0.009981 | +0.001512 | +0.003627 | +0.003231 |
| 4549 | +0.001138 | -0.000780 | +0.004286 | +0.001331 | +0.003323 | +0.001318 |
| 4621 | +0.000549 | -0.000198 | +0.011663 | +0.001801 | +0.006489 | +0.002894 |
| 4703 | +0.001219 | +0.000699 | +0.010196 | +0.001533 | +0.005767 | +0.001980 |
| 4783 | +0.008107 | +0.004348 | +0.012722 | +0.006438 | +0.013926 | +0.003283 |
| 4861 | +0.001120 | +0.000543 | +0.005384 | +0.000783 | +0.003175 | +0.000214 |

### Is the gain specific to the missing input?

Secondary check on starts 4327, 4391, 4481, 4549, 4621, 4703, 4783, 4861. Positive savings mean better prediction. Extra saving subtracts the gain after restoration. These intervals use the listed starts only.

| Site | Method | Damaged saving | Restored saving | Extra saving | Pass |
|---|---|---:|---:|---:|---|
| Early | Matrix, teacher | +0.003220 [+0.000900, +0.005539] | -0.000526 [-0.003071, +0.002019] | +0.003746 [-0.000104, +0.007596] | No |
| Early | Gate, teacher | +0.001024 [+0.000471, +0.001576] | -0.000464 [-0.002064, +0.001135] | +0.001488 [-0.000223, +0.003199] | No |
| Early | Matrix, labels | +0.012163 [+0.009167, +0.015159] | +0.010317 [+0.007689, +0.012945] | +0.001846 [-0.000315, +0.004008] | No |
| Late | Matrix, teacher | +0.004518 [+0.000014, +0.009022] | -0.002946 [-0.005279, -0.000613] | +0.007464 [+0.001427, +0.013502] | Yes |
| Late | Gate, teacher | +0.002117 [-0.000565, +0.004798] | -0.001244 [-0.002427, -0.000061] | +0.003361 [-0.000032, +0.006754] | No |
| Late | Matrix, labels | +0.010534 [+0.007069, +0.013999] | +0.006078 [+0.003442, +0.008715] | +0.004456 [-0.000174, +0.009085] | No |

Difference in extra saving for the matrix, teacher minus labels.

- Early remaining, +0.001900 [+0.000115, +0.003684]
- Late remaining, +0.003009 [+0.001518, +0.004499]

### Training with both inputs present

[Exploratory design](REPAIR_PRACTICE.md) · [Estimates](repair_new_practice.json) · [Control 0](repair_new_intact_0.json) · [Control 1](repair_new_intact_1.json)

Ordinary saving compares the intact-trained adapter with no update. Practice advantage compares training with the other input missing to ordinary adaptation. Interaction subtracts the advantage after restoration from the advantage with the other input missing. The final column is the range of means after omitting one start at a time.

| Site | Contrast | Paired mean and interval | Python | English | Positive | Seven-start range |
|---|---|---:|---:|---:|---:|---:|
| Early | Ordinary saving under damage | +0.010982 [+0.008402, +0.013563] | +0.008419 [+0.004406, +0.012432] | +0.013546 [+0.011344, +0.015747] | 8/8 | +0.010127 to +0.011415 |
| Early | Ordinary saving when intact | +0.010751 [+0.008287, +0.013215] | +0.008301 [+0.004651, +0.011951] | +0.013201 [+0.010929, +0.015473] | 8/8 | +0.010044 to +0.011239 |
| Early | Practice advantage under damage | +0.001181 [-0.000343, +0.002705] | +0.000758 [-0.000161, +0.001676] | +0.001604 [-0.000771, +0.003979] | 7/8 | +0.000552 to +0.001366 |
| Early | Practice advantage when intact | -0.000434 [-0.001455, +0.000587] | -0.000485 [-0.001725, +0.000756] | -0.000383 [-0.001280, +0.000513] | 5/8 | -0.000533 to -0.000024 |
| Early | Interaction | +0.001615 [-0.000848, +0.004078] | +0.001242 [-0.000470, +0.002955] | +0.001987 [-0.001230, +0.005204] | 8/8 | +0.000576 to +0.001819 |
| Late | Ordinary saving under damage | +0.007532 [+0.005509, +0.009555] | +0.006397 [+0.004776, +0.008017] | +0.008667 [+0.005809, +0.011526] | 8/8 | +0.007086 to +0.008061 |
| Late | Ordinary saving when intact | +0.007131 [+0.004947, +0.009316] | +0.005961 [+0.003847, +0.008076] | +0.008302 [+0.005525, +0.011078] | 8/8 | +0.006645 to +0.007585 |
| Late | Practice advantage under damage | +0.003002 [+0.000250, +0.005754] | +0.003141 [-0.000919, +0.007202] | +0.002863 [-0.000828, +0.006554] | 8/8 | +0.002236 to +0.003366 |
| Late | Practice advantage when intact | -0.001053 [-0.002780, +0.000674] | -0.000870 [-0.003022, +0.001283] | -0.001236 [-0.002658, +0.000185] | 2/8 | -0.001226 to -0.000339 |
| Late | Interaction | +0.004055 [-0.000115, +0.008225] | +0.004011 [-0.000617, +0.008639] | +0.004099 [-0.000956, +0.009155] | 8/8 | +0.002575 to +0.004582 |
