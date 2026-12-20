# Which layer depends on the shortcut?

[Interpretation](STEER_RESULTS.md) · [Primary design](STEER_DESIGN.md) · [Matched-access control](STEER_CONTROL.md)

Methods are named for the layer intended to keep receiving feedback or for the site left unpenalized. The early and late recipients are blocks two and four. All eight starts use the same evaluation panel. Unadjusted intervals use paired differences across starts. Positive removal costs indicate worse loss after cutting the named copy.

## Absolute held-out results

| Training | Intact | Early cut | Late cut | Both cut | Early cost | Late cost | Both cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 3.567349 | 3.575211 | 3.573834 | 3.582774 | 0.007862 | 0.006485 | 0.015426 |
| Neither | 3.573232 | 3.578440 | 3.578307 | 3.584345 | 0.005209 | 0.005075 | 0.011113 |
| Return early | 3.574444 | 3.580137 | 3.579739 | 3.586293 | 0.005693 | 0.005295 | 0.011849 |
| Return late | 3.573178 | 3.578338 | 3.579971 | 3.586279 | 0.005160 | 0.006793 | 0.013101 |
| Favor early | 3.574739 | 3.581076 | 3.574767 | 3.581122 | 0.006336 | 0.000028 | 0.006382 |
| Favor late | 3.573647 | 3.573492 | 3.580256 | 3.580137 | -0.000154 | 0.006610 | 0.006491 |

Intact and cut losses in bits per target byte, averaged over 256 Python and 256 English windows per start. Top-one accuracy and choice changes below are in percent of target bytes. Gate columns show mean squared signed gate output with the model intact.

| Training | Intact accuracy | Early cut | Late cut | Both cut | Early flips | Late flips | Both flips | Early gate | Late gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 35.6138 | 35.4755 | 35.5171 | 35.3886 | 4.2965 | 4.0815 | 6.3297 | 0.188671 | 0.423437 |
| Neither | 35.4887 | 35.4300 | 35.4216 | 35.3254 | 3.6972 | 3.4708 | 5.4722 | 0.169061 | 0.374750 |
| Return early | 35.4561 | 35.3191 | 35.3754 | 35.2247 | 4.1767 | 3.5112 | 5.7907 | 0.183977 | 0.387273 |
| Return late | 35.4803 | 35.4200 | 35.4019 | 35.3397 | 4.0720 | 4.0760 | 6.0511 | 0.183307 | 0.418163 |
| Favor early | 35.3798 | 35.2837 | 35.3825 | 35.2764 | 4.0060 | 0.2195 | 4.0148 | 0.178800 | 0.001427 |
| Favor late | 35.4219 | 35.4248 | 35.3825 | 35.3895 | 0.4517 | 4.2862 | 4.3282 | 0.002082 | 0.425723 |

## Stop the return gradient at the other recipient

Shift is the increase in that site’s removal cost when the assignment favors it. Preference is its cost minus the other site’s cost within that assignment. Increase and decrease compare with full feedback. A decrease is positive when the site is less vulnerable under the opposite assignment. Intact cost is candidate minus full. Savings compare full minus candidate after removing both copies.

| Difference | Python | English | Both, paired 95% interval | Positive |
|---|---:|---:|---:|---:|
| early shift | -0.000129 | +0.001196 | +0.000533 [-0.001601, +0.002667] | 5/8 |
| late shift | +0.002454 | +0.000542 | +0.001498 [-0.000109, +0.003104] | 5/8 |
| average shift | +0.001162 | +0.000869 | +0.001016 [-0.000138, +0.002169] | 7/8 |
| early preference | +0.000397 | +0.000398 | +0.000398 [-0.001842, +0.002637] | 5/8 |
| late preference | +0.001927 | +0.001339 | +0.001633 [-0.000759, +0.004025] | 6/8 |
| early cost | +0.010627 | +0.003564 | +0.007095 [+0.002428, +0.011763] | 7/8 |
| late cost | +0.006894 | +0.004765 | +0.005829 [+0.000622, +0.011036] | 6/8 |
| early increase | -0.003061 | -0.001278 | -0.002169 [-0.005169, +0.000830] | 2/8 |
| early decrease | +0.002932 | +0.002474 | +0.002703 [-0.000056, +0.005461] | 7/8 |
| late increase | +0.000572 | +0.000043 | +0.000308 [-0.000944, +0.001560] | 4/8 |
| late decrease | +0.001881 | +0.000499 | +0.001190 [-0.000220, +0.002600] | 7/8 |
| early cut saving | -0.005580 | -0.001457 | -0.003519 [-0.010789, +0.003752] | 2/8 |
| late cut saving | -0.004666 | -0.002344 | -0.003505 [-0.008857, +0.001847] | 3/8 |
| early penalty reduction | +0.005047 | +0.002107 | +0.003577 [-0.000720, +0.007873] | 6/8 |
| late penalty reduction | +0.002227 | +0.002421 | +0.002324 [-0.000290, +0.004939] | 7/8 |
| early accuracy gain (pp) | -0.226974 | -0.088501 | -0.157738 [-0.345503, +0.030027] | 3/8 |
| late accuracy gain (pp) | -0.186539 | -0.080490 | -0.133514 [-0.316922, +0.049893] | 2/8 |
| accuracy drop early shift (pp) | +0.035095 | +0.118256 | +0.076675 [-0.028657, +0.182008] | 5/8 |
| accuracy drop late shift (pp) | -0.001144 | -0.003433 | -0.002289 [-0.049417, +0.044839] | 4/8 |
| flips early shift (pp) | +0.107574 | +0.101852 | +0.104713 [-0.414406, +0.623833] | 4/8 |
| flips late shift (pp) | +0.712204 | +0.417328 | +0.564766 [+0.114359, +1.015173] | 7/8 |
| gate early shift | +0.002043 | -0.000703 | +0.000670 [-0.026132, +0.027471] | 4/8 |
| gate late shift | +0.030175 | +0.031606 | +0.030890 [-0.005402, +0.067183] | 6/8 |

### Variation by training start

| Seed | Early shift | Late shift | Early intact cost | Late intact cost | Early cut saving | Late cut saving |
|---|---:|---:|---:|---:|---:|---:|
| 3163 | +0.002493 | -0.000466 | -0.000234 | -0.002769 | -0.000546 | +0.005143 |
| 3229 | -0.002773 | +0.004236 | +0.000610 | +0.005342 | +0.005589 | -0.006579 |
| 3301 | +0.004754 | +0.002518 | +0.011561 | +0.003840 | -0.012945 | -0.003744 |
| 3373 | -0.000599 | +0.004155 | +0.003008 | +0.005776 | +0.011842 | +0.002570 |
| 3449 | +0.000011 | +0.000252 | +0.008184 | +0.006487 | -0.006398 | -0.005028 |
| 3517 | +0.000415 | +0.001401 | +0.007829 | -0.000586 | -0.006158 | +0.001194 |
| 3581 | +0.002313 | -0.000022 | +0.015782 | +0.012121 | -0.012887 | -0.006622 |
| 3659 | -0.002347 | -0.000092 | +0.010022 | +0.016424 | -0.006645 | -0.014974 |

### How sensitive are the averages to one start?

Exploratory check in bits per byte. Remove each start once and recompute the mean on the other seven. The range describes the resulting estimates. It is not a confidence interval. The paired decisions use all eight starts.

| Quantity | Median | Smallest seven-start mean | Largest seven-start mean |
|---|---:|---:|---:|
| early shift | +0.000213 | -0.000070 | +0.001006 |
| late shift | +0.000826 | +0.001107 | +0.001778 |
| early preference | +0.000287 | -0.000208 | +0.000856 |
| late preference | +0.001578 | +0.001176 | +0.002216 |
| early cost | +0.008007 | +0.005854 | +0.008142 |
| late cost | +0.005559 | +0.004316 | +0.007058 |
| early cut saving | -0.006278 | -0.005713 | -0.002172 |
| late cut saving | -0.004386 | -0.004741 | -0.001867 |

## Penalize the other gate

Shift is the increase in that site’s removal cost when the assignment favors it. Preference is its cost minus the other site’s cost within that assignment. Increase and decrease compare with full feedback. A decrease is positive when the site is less vulnerable under the opposite assignment. Intact cost is candidate minus full. Savings compare full minus candidate after removing both copies.

| Difference | Python | English | Both, paired 95% interval | Positive |
|---|---:|---:|---:|---:|
| early shift | +0.005914 | +0.007066 | +0.006490 [+0.003426, +0.009554] | 8/8 |
| late shift | +0.005912 | +0.007252 | +0.006582 [+0.003480, +0.009683] | 8/8 |
| average shift | +0.005913 | +0.007159 | +0.006536 [+0.003938, +0.009134] | 8/8 |
| early preference | +0.005971 | +0.006646 | +0.006308 [+0.003324, +0.009292] | 8/8 |
| late preference | +0.005855 | +0.007672 | +0.006764 [+0.003670, +0.009857] | 8/8 |
| early cost | +0.010224 | +0.004557 | +0.007391 [+0.003706, +0.011075] | 8/8 |
| late cost | +0.005691 | +0.006904 | +0.006298 [-0.002602, +0.015198] | 4/8 |
| early increase | -0.001903 | -0.001150 | -0.001526 [-0.005490, +0.002438] | 3/8 |
| early decrease | +0.007817 | +0.008216 | +0.008016 [+0.002549, +0.013484] | 8/8 |
| late increase | -0.000385 | +0.000634 | +0.000125 [-0.001435, +0.001684] | 5/8 |
| late decrease | +0.006297 | +0.006617 | +0.006457 [+0.003131, +0.009783] | 8/8 |
| early cut saving | -0.001238 | +0.004544 | +0.001653 [-0.004749, +0.008054] | 4/8 |
| late cut saving | +0.003283 | +0.001992 | +0.002637 [-0.010100, +0.015375] | 4/8 |
| early penalty reduction | +0.008986 | +0.009101 | +0.009043 [+0.001360, +0.016727] | 8/8 |
| late penalty reduction | +0.008974 | +0.008896 | +0.008935 [+0.002120, +0.015751] | 8/8 |
| early accuracy gain (pp) | -0.305557 | -0.162506 | -0.234032 [-0.370411, -0.097652] | 1/8 |
| late accuracy gain (pp) | -0.175858 | -0.207901 | -0.191879 [-0.434585, +0.050827] | 2/8 |
| accuracy drop early shift (pp) | +0.051498 | +0.146484 | +0.098991 [-0.003914, +0.201896] | 7/8 |
| accuracy drop late shift (pp) | +0.074387 | +0.009918 | +0.042152 [-0.030747, +0.115052] | 5/8 |
| flips early shift (pp) | +3.453827 | +3.654861 | +3.554344 [+2.570936, +4.537752] | 8/8 |
| flips late shift (pp) | +4.244232 | +3.889084 | +4.066658 [+3.404592, +4.728724] | 8/8 |
| gate early shift | +0.169186 | +0.184250 | +0.176718 [+0.142228, +0.211207] | 8/8 |
| gate late shift | +0.413632 | +0.434959 | +0.424296 [+0.380107, +0.468485] | 8/8 |

### Variation by training start

| Seed | Early shift | Late shift | Early intact cost | Late intact cost | Early cut saving | Late cut saving |
|---|---:|---:|---:|---:|---:|---:|
| 3163 | +0.002470 | +0.007687 | +0.004520 | -0.004000 | +0.003459 | +0.006776 |
| 3229 | +0.007157 | +0.010489 | +0.003484 | -0.001801 | +0.006147 | +0.008126 |
| 3301 | +0.005678 | +0.007199 | +0.001761 | +0.007407 | +0.006212 | -0.001147 |
| 3373 | +0.010549 | +0.012784 | +0.014984 | -0.004053 | +0.015754 | +0.032662 |
| 3449 | +0.003507 | +0.002017 | +0.010274 | -0.001308 | -0.005521 | +0.007530 |
| 3517 | +0.011402 | +0.004971 | +0.005660 | +0.015773 | -0.005076 | -0.008717 |
| 3581 | +0.009158 | +0.004634 | +0.010821 | +0.015080 | -0.006048 | -0.005875 |
| 3659 | +0.002002 | +0.002872 | +0.007621 | +0.023285 | -0.001707 | -0.018257 |

### How sensitive are the averages to one start?

Exploratory check in bits per byte. Remove each start once and recompute the mean on the other seven. The range describes the resulting estimates. It is not a confidence interval. The paired decisions use all eight starts.

| Quantity | Median | Smallest seven-start mean | Largest seven-start mean |
|---|---:|---:|---:|
| early shift | +0.006418 | +0.005789 | +0.007131 |
| late shift | +0.006085 | +0.005696 | +0.007234 |
| early preference | +0.005944 | +0.005646 | +0.006911 |
| late preference | +0.006535 | +0.005920 | +0.007447 |
| early cost | +0.006641 | +0.006306 | +0.008195 |
| late cost | +0.003050 | +0.003871 | +0.007777 |
| early cut saving | +0.000876 | -0.000362 | +0.002753 |
| late cut saving | +0.002815 | -0.001652 | +0.005622 |

## How the two feedback paths interact

Effects of restoring a gradient to the source from one recipient, averaged over the other path’s two settings. Interaction is full plus neither minus the two single-return arms. Positive values mean higher loss or higher removal cost. For intact accuracy they mean a larger percentage correct.

| Quantity | Early return | Late return | Interaction | Full minus neither |
|---|---:|---:|---:|---:|
| intact | -0.002309 [-0.007352, +0.002735] | -0.003575 [-0.007262, +0.000113] | -0.007041 [-0.012560, -0.001523] | -0.005883 [-0.013430, +0.001664] |
| early penalty | +0.001594 [-0.000002, +0.003189] | +0.001060 [-0.000836, +0.002957] | +0.002218 [-0.000612, +0.005049] | +0.002654 [-0.000126, +0.005434] |
| late penalty | -0.000044 [-0.000788, +0.000700] | +0.001454 [+0.000245, +0.002663] | -0.000528 [-0.001903, +0.000847] | +0.001410 [+0.000206, +0.002614] |
| both penalty | +0.001530 [-0.000004, +0.003064] | +0.002783 [-0.000258, +0.005823] | +0.001589 [-0.001467, +0.004644] | +0.004313 [+0.000803, +0.007822] |
| both | -0.000779 [-0.006469, +0.004911] | -0.000792 [-0.006787, +0.005203] | -0.005453 [-0.010985, +0.000079] | -0.001571 [-0.010798, +0.007657] |
| intact accuracy | +0.050449 [-0.128664, +0.229563] | +0.074673 [-0.016747, +0.166092] | +0.166130 [-0.141363, +0.473623] | +0.125122 [-0.124673, +0.374917] |

## Same site available in both models

Secondary check on the six starts after the first two. Both models lose access to the discouraged site. Savings compare full feedback with the penalty-trained model. The selective contrast subtracts the saving with both inputs removed.

| Retained site | Matched saving | Both removed saving | Selective difference |
|---|---:|---:|---:|
| early | -0.002797 [-0.007041, +0.001446] | +0.000602 [-0.008551, +0.009755] | -0.003400 [-0.010563, +0.003764] |
| late | -0.000102 [-0.016343, +0.016139] | +0.001033 [-0.017517, +0.019583] | -0.001135 [-0.004034, +0.001765] |

[Machine-readable results](steer_summary.json) · [Worker 0](steer_0.json) · [Worker 1](steer_1.json)

# Follow-up on the second panel

[Interpretation](STEER_RESULTS.md) · [Follow-up design](STEER_REPEAT.md) · [Matched-access control](STEER_CONTROL.md)

Methods are named for the layer intended to keep receiving feedback or for the site left unpenalized. The early and late recipients are blocks two and four. All eight starts use the same evaluation panel. Unadjusted intervals use paired differences across starts. Positive removal costs indicate worse loss after cutting the named copy.

## Absolute held-out results

| Training | Intact | Early cut | Late cut | Both cut | Early cost | Late cost | Both cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 3.566053 | 3.572317 | 3.573070 | 3.579791 | 0.006264 | 0.007017 | 0.013738 |
| Favor early | 3.561940 | 3.568527 | 3.562048 | 3.568648 | 0.006587 | 0.000108 | 0.006708 |
| Favor late | 3.567503 | 3.567425 | 3.573549 | 3.573483 | -0.000077 | 0.006046 | 0.005980 |

Intact and cut losses in bits per target byte, averaged over 256 Python and 256 English windows per start. Top-one accuracy and choice changes below are in percent of target bytes. Gate columns show mean squared signed gate output with the model intact.

| Training | Intact accuracy | Early cut | Late cut | Both cut | Early flips | Late flips | Both flips | Early gate | Late gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 35.2289 | 35.1311 | 35.1213 | 35.0151 | 4.6288 | 3.5915 | 6.3391 | 0.207329 | 0.395744 |
| Favor early | 35.3437 | 35.2118 | 35.3407 | 35.2110 | 4.6246 | 0.1987 | 4.6467 | 0.200070 | 0.001651 |
| Favor late | 35.2924 | 35.2898 | 35.2100 | 35.1976 | 0.4055 | 3.5139 | 3.5721 | 0.002185 | 0.385259 |

## Penalize the other gate

Shift is the increase in that site’s removal cost when the assignment favors it. Preference is its cost minus the other site’s cost within that assignment. Increase and decrease compare with full feedback. A decrease is positive when the site is less vulnerable under the opposite assignment. Intact cost is candidate minus full. Savings compare full minus candidate after removing both copies.

| Difference | Python | English | Both, paired 95% interval | Positive |
|---|---:|---:|---:|---:|
| early shift | +0.005656 | +0.007672 | +0.006664 [+0.004310, +0.009018] | 8/8 |
| late shift | +0.007436 | +0.004441 | +0.005938 [+0.002676, +0.009201] | 8/8 |
| average shift | +0.006546 | +0.006057 | +0.006301 [+0.004278, +0.008325] | 8/8 |
| early preference | +0.005450 | +0.007508 | +0.006479 [+0.004166, +0.008792] | 8/8 |
| late preference | +0.007641 | +0.004606 | +0.006123 [+0.002798, +0.009449] | 8/8 |
| early cost | -0.005238 | -0.002987 | -0.004113 [-0.014652, +0.006426] | 3/8 |
| late cost | -0.000166 | +0.003066 | +0.001450 [-0.013064, +0.015963] | 3/8 |
| early increase | -0.000951 | +0.001597 | +0.000323 [-0.001987, +0.002633] | 5/8 |
| early decrease | +0.006607 | +0.006075 | +0.006341 [+0.003231, +0.009451] | 8/8 |
| late increase | -0.001371 | -0.000570 | -0.000970 [-0.002132, +0.000191] | 1/8 |
| late decrease | +0.008806 | +0.005011 | +0.006909 [+0.003930, +0.009888] | 8/8 |
| early cut saving | +0.015310 | +0.006977 | +0.011143 [-0.000090, +0.022377] | 6/8 |
| late cut saving | +0.008465 | +0.004152 | +0.006308 [-0.008325, +0.020942] | 5/8 |
| early penalty reduction | +0.010072 | +0.003989 | +0.007030 [+0.003353, +0.010708] | 8/8 |
| late penalty reduction | +0.008298 | +0.007218 | +0.007758 [+0.004192, +0.011324] | 8/8 |
| early accuracy gain (pp) | +0.181961 | +0.047684 | +0.114822 [-0.168426, +0.398071] | 5/8 |
| late accuracy gain (pp) | +0.165558 | -0.038528 | +0.063515 [-0.204225, +0.331254] | 5/8 |
| accuracy drop early shift (pp) | +0.080872 | +0.177765 | +0.129318 [+0.083695, +0.174941] | 8/8 |
| accuracy drop late shift (pp) | +0.045395 | +0.113297 | +0.079346 [-0.018224, +0.176915] | 4/8 |
| flips early shift (pp) | +4.100800 | +4.337311 | +4.219055 [+2.972925, +5.465185] | 8/8 |
| flips late shift (pp) | +3.250504 | +3.379822 | +3.315163 [+2.346359, +4.283966] | 8/8 |
| gate early shift | +0.190480 | +0.205289 | +0.197885 [+0.147794, +0.247975] | 8/8 |
| gate late shift | +0.357580 | +0.409636 | +0.383608 [+0.261605, +0.505612] | 8/8 |

### Variation by training start

| Seed | Early shift | Late shift | Early intact cost | Late intact cost | Early cut saving | Late cut saving |
|---|---:|---:|---:|---:|---:|---:|
| 3733 | +0.005578 | +0.004443 | -0.013925 | -0.019342 | +0.025455 | +0.032076 |
| 3803 | +0.010675 | +0.003541 | +0.001641 | +0.026133 | +0.001409 | -0.015981 |
| 3877 | +0.011130 | +0.004816 | +0.010911 | +0.014912 | -0.003349 | -0.000991 |
| 3947 | +0.005315 | +0.009425 | +0.009735 | -0.002007 | -0.002022 | +0.005596 |
| 4019 | +0.005448 | +0.011425 | -0.009649 | -0.011439 | +0.024530 | +0.020349 |
| 4091 | +0.003891 | +0.001325 | -0.026926 | -0.014901 | +0.029567 | +0.020054 |
| 4159 | +0.007251 | +0.010364 | -0.004362 | -0.003604 | +0.010254 | +0.006382 |
| 4231 | +0.004026 | +0.002166 | -0.000326 | +0.021844 | +0.003301 | -0.017018 |

### How sensitive are the averages to one start?

Exploratory check in bits per byte. Remove each start once and recompute the mean on the other seven. The range describes the resulting estimates. It is not a confidence interval. The paired decisions use all eight starts.

| Quantity | Median | Smallest seven-start mean | Largest seven-start mean |
|---|---:|---:|---:|
| early shift | +0.005513 | +0.006026 | +0.007060 |
| late shift | +0.004630 | +0.005155 | +0.006597 |
| early preference | +0.005219 | +0.005885 | +0.006861 |
| late preference | +0.004987 | +0.005302 | +0.006828 |
| early cost | -0.002344 | -0.006259 | -0.000854 |
| late cost | -0.002805 | -0.002077 | +0.004420 |
| early cut saving | +0.006777 | +0.008511 | +0.013214 |
| late cut saving | +0.005989 | +0.002627 | +0.009641 |

## Same site available in both models

Follow-up on all eight additional starts. Both models lose access to the discouraged site. Savings compare full feedback with the penalty-trained model. The selective contrast subtracts the saving with both inputs removed.

| Retained site | Matched saving | Both removed saving | Selective difference |
|---|---:|---:|---:|
| early | +0.011021 [+0.000586, +0.021457] | +0.011143 [-0.000090, +0.022377] | -0.000122 [-0.002761, +0.002518] |
| late | +0.004891 [-0.009213, +0.018996] | +0.006308 [-0.008325, +0.020942] | -0.001417 [-0.002615, -0.000219] |

[Machine-readable results](steer_repeat_summary.json) · [Worker 0](steer_repeat_0.json) · [Worker 1](steer_repeat_1.json)
