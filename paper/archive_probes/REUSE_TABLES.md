# Supplementary results for the shared-value studies

Losses are bits per target byte. Values in brackets are 95% intervals. For the small training experiment each observation is a seed. For the 68M tests the intervals are paired document bootstraps conditional on the trained checkpoints. See the [protocols and interpretation](REUSE_RESULTS.md).

## Small hybrid training

| Training rule | Inference scale | Python | English | Mean |
|---|---:|---:|---:|---:|
| base | absent | 3.664114 | 3.448300 | 3.556207 |
| detached | 1.0 | 3.665608 | 3.440390 | 3.552999 |
| detached | 0.5 | 3.666515 | 3.441770 | 3.554142 |
| detached | 0.0 | 3.671221 | 3.448856 | 3.560038 |
| signed | 1.0 | 3.658627 | 3.440233 | 3.549430 |
| signed | 0.5 | 3.661248 | 3.442124 | 3.551686 |
| signed | 0.0 | 3.670205 | 3.453080 | 3.561642 |
| missing | 1.0 | 3.667582 | 3.449509 | 3.558545 |
| missing | 0.5 | 3.668248 | 3.449881 | 3.559064 |
| missing | 0.0 | 3.670998 | 3.452137 | 3.561568 |
| blocked_missing | 1.0 | 3.661984 | 3.448241 | 3.555112 |
| blocked_missing | 0.5 | 3.662178 | 3.448393 | 3.555285 |
| blocked_missing | 0.0 | 3.664157 | 3.450267 | 3.557212 |
| steady | 1.0 | 3.654493 | 3.442028 | 3.548261 |
| steady | 0.5 | 3.655085 | 3.441820 | 3.548452 |
| steady | 0.0 | 3.660352 | 3.448715 | 3.554534 |
| steady | 0.75 | 3.654396 | 3.441400 | 3.547898 |

### Paired contrasts

Positive benefits favor the named intervention. A positive cost indicates harm. Excess is the deletion penalty under full feedback minus the penalty under blocking. Interaction compares how much missing-source training reduces the deletion penalty under full versus blocked feedback.

| Contrast | Python | English | Both [95% interval] | Positive seeds |
|---|---:|---:|---:|---:|
| excess | +0.005965 | +0.004381 | +0.005173 [+0.002513, +0.007833] | 8/8 |
| full benefit | +0.006981 | +0.000158 | +0.003569 [-0.002597, +0.009735] | 6/8 |
| full cut benefit | +0.001016 | -0.004224 | -0.001604 [-0.008465, +0.005257] | 3/8 |
| full over base | +0.005488 | +0.008068 | +0.006778 [+0.000020, +0.013535] | 7/8 |
| missing intact cost | +0.008955 | +0.009276 | +0.009116 [+0.003238, +0.014993] | 8/8 |
| missing cut benefit | -0.000793 | +0.000943 | +0.000075 [-0.006836, +0.006986] | 3/8 |
| missing half benefit | -0.007000 | -0.007757 | -0.007378 [-0.013098, -0.001659] | 1/8 |
| missing over base | -0.003468 | -0.001209 | -0.002338 [-0.009971, +0.005295] | 1/8 |
| missing cut over base | -0.006884 | -0.003837 | -0.005360 [-0.013090, +0.002369] | 1/8 |
| missing over steady intact | -0.013089 | -0.007480 | -0.010285 [-0.016791, -0.003779] | 0/8 |
| missing over steady matched | -0.013186 | -0.008109 | -0.010647 [-0.016973, -0.004322] | 0/8 |
| missing over steady cut | -0.010646 | -0.003422 | -0.007034 [-0.012586, -0.001482] | 1/8 |
| missing reduction | +0.008162 | +0.010219 | +0.009190 [+0.004227, +0.014154] | 8/8 |
| blocked reduction | +0.003441 | +0.006439 | +0.004940 [+0.002025, +0.007854] | 7/8 |
| blocked missing intact cost | -0.003624 | +0.007850 | +0.002113 [-0.001234, +0.005461] | 5/8 |
| blocked missing cut benefit | +0.007064 | -0.001411 | +0.002826 [-0.002623, +0.008276] | 5/8 |
| interaction | +0.004722 | +0.003780 | +0.004251 [+0.001171, +0.007330] | 7/8 |
| missing mixture gain | -0.004874 | -0.004167 | -0.004520 [-0.010436, +0.001395] | 2/8 |
| missing mixture over base | -0.005176 | -0.002523 | -0.003849 [-0.011473, +0.003775] | 1/8 |

### Seed-level outcomes

| Seed | Extra deletion cost | Full vs blocked benefit | Full vs base benefit | Intact cost of masking | Benefit when removed |
|---|---:|---:|---:|---:|---:|
| 2039 | +0.004192 | +0.001641 | +0.006109 | +0.006666 | -0.000491 |
| 2081 | +0.000172 | +0.002354 | +0.018874 | +0.000255 | +0.001504 |
| 2143 | +0.001974 | -0.003674 | +0.000118 | +0.005384 | -0.000370 |
| 2203 | +0.005787 | +0.005003 | +0.003866 | +0.013132 | -0.004734 |
| 2281 | +0.009366 | +0.003271 | +0.005367 | +0.012163 | +0.005507 |
| 2347 | +0.005967 | +0.012389 | +0.009436 | +0.018574 | -0.004856 |
| 2417 | +0.004767 | +0.014810 | +0.016267 | +0.016486 | -0.011968 |
| 2503 | +0.009160 | -0.007240 | -0.005816 | +0.000266 | +0.016007 |

## Recipient groups

### Filtered panel

Full and blocked columns report changes from intact or contrasts of those changes. The remaining columns report full minus blocked. Each seed averages both domains equally. Each domain averages both seeds equally.

| Edit | Full | Blocked | Seed 42 | Seed 137 | Python | English | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| early | +0.035992 | +0.030036 | +0.006963 | +0.004950 | +0.008496 | +0.003417 | +0.005957 [+0.002807, +0.009560] |
| late | +0.325268 | +0.183883 | +0.143393 | +0.139376 | +0.189673 | +0.093097 | +0.141385 [+0.124000, +0.162878] |
| odd | +0.125382 | +0.061500 | +0.091149 | +0.036614 | +0.081397 | +0.046367 | +0.063882 [+0.056940, +0.072004] |
| even | +0.198846 | +0.127910 | +0.056716 | +0.085155 | +0.100422 | +0.041449 | +0.070935 [+0.058627, +0.086221] |
| all | +0.471111 | +0.297636 | +0.181056 | +0.165893 | +0.236097 | +0.110853 | +0.173475 [+0.152644, +0.197947] |
| depth interaction | +0.109851 | +0.083717 | +0.030700 | +0.021566 | +0.037928 | +0.014338 | +0.026133 [+0.020939, +0.031594] |
| parity interaction | +0.146883 | +0.108226 | +0.033191 | +0.044124 | +0.054278 | +0.023037 | +0.038658 [+0.028506, +0.049002] |

### Original panel

Full and blocked columns report changes from intact or contrasts of those changes. The remaining columns report full minus blocked. Each seed averages both domains equally. Each domain averages both seeds equally.

| Edit | Full | Blocked | Seed 42 | Seed 137 | Python | English | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| early | +0.035933 | +0.029295 | +0.007793 | +0.005482 | +0.009843 | +0.003433 | +0.006638 [+0.003514, +0.009974] |
| late | +0.323666 | +0.181692 | +0.143974 | +0.139973 | +0.190295 | +0.093652 | +0.141974 [+0.126076, +0.160926] |
| odd | +0.125071 | +0.060526 | +0.091564 | +0.037525 | +0.082271 | +0.046818 | +0.064544 [+0.058217, +0.071559] |
| even | +0.196898 | +0.126535 | +0.057018 | +0.083708 | +0.099055 | +0.041671 | +0.070363 [+0.059467, +0.083595] |
| all | +0.471887 | +0.295805 | +0.184786 | +0.167378 | +0.240529 | +0.111635 | +0.176082 [+0.156659, +0.197927] |
| depth interaction | +0.112289 | +0.084818 | +0.033019 | +0.021923 | +0.040391 | +0.014550 | +0.027471 [+0.022076, +0.033241] |
| parity interaction | +0.149919 | +0.108744 | +0.036205 | +0.046145 | +0.059204 | +0.023146 | +0.041175 [+0.031243, +0.051483] |


## Current and preceding tokens

### Filtered panel

Full and blocked columns report changes from intact or contrasts of those changes. The remaining columns report full minus blocked. Each seed averages both domains equally. Each domain averages both seeds equally.

| Edit | Full | Blocked | Seed 42 | Seed 137 | Python | English | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | +0.000264 | +0.000347 | +0.000556 | -0.000723 | +0.000017 | -0.000184 | -0.000084 [-0.000774, +0.000650] |
| past | +0.499676 | +0.318238 | +0.207037 | +0.155839 | +0.251269 | +0.111607 | +0.181438 [+0.137618, +0.240582] |
| short current | +0.000264 | +0.000347 | +0.000556 | -0.000723 | +0.000017 | -0.000184 | -0.000084 [-0.000774, +0.000650] |
| short past | +0.000099 | +0.000971 | -0.000345 | -0.001398 | -0.001685 | -0.000058 | -0.000871 [-0.001568, -0.000176] |
| cut | +0.542437 | +0.337323 | +0.227772 | +0.182455 | +0.287571 | +0.122656 | +0.205114 [+0.149819, +0.279727] |
| gap | +0.499413 | +0.317891 | +0.206481 | +0.156562 | +0.251252 | +0.111791 | +0.181522 [+0.137837, +0.240354] |
| short gap | -0.000165 | +0.000623 | -0.000901 | -0.000674 | -0.001702 | +0.000126 | -0.000788 [-0.001761, +0.000220] |

### Original panel

Full and blocked columns report changes from intact or contrasts of those changes. The remaining columns report full minus blocked. Each seed averages both domains equally. Each domain averages both seeds equally.

| Edit | Full | Blocked | Seed 42 | Seed 137 | Python | English | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | +0.000226 | +0.000373 | +0.000405 | -0.000701 | -0.000111 | -0.000184 | -0.000148 [-0.000787, +0.000528] |
| past | +0.483801 | +0.308055 | +0.201686 | +0.149807 | +0.239885 | +0.111607 | +0.175746 [+0.135127, +0.230744] |
| short current | +0.000226 | +0.000373 | +0.000405 | -0.000701 | -0.000111 | -0.000184 | -0.000148 [-0.000787, +0.000528] |
| short past | +0.000116 | +0.000866 | -0.000179 | -0.001321 | -0.001443 | -0.000058 | -0.000750 [-0.001416, -0.000099] |
| cut | +0.524576 | +0.327506 | +0.220565 | +0.173574 | +0.271483 | +0.122656 | +0.197070 [+0.146002, +0.265955] |
| gap | +0.483575 | +0.307682 | +0.201280 | +0.150507 | +0.239997 | +0.111791 | +0.175894 [+0.135437, +0.230805] |
| short gap | -0.000110 | +0.000493 | -0.000585 | -0.000620 | -0.001331 | +0.000126 | -0.000602 [-0.001529, +0.000337] |

## Constant multiplier confirmation on eight further starts

The attenuated model uses 0.75 in training and ordinary prediction. The full model uses 1. The cut saving is full loss minus attenuated loss after deletion. A positive ordinary cost means that attenuation harmed intact prediction.

| Contrast | Python | English | Both [95% interval] | Positive seeds |
|---|---:|---:|---:|---:|
| ordinary cost | +0.007054 | +0.004540 | +0.005797 [-0.000221, +0.011814] | 5/8 |
| cut saving | -0.004747 | +0.000097 | -0.002325 [-0.009615, +0.004966] | 3/8 |
| ordinary vs base | +0.009512 | +0.005755 | +0.007633 [-0.001296, +0.016563] | 6/8 |
| cut vs base | +0.001538 | +0.000107 | +0.000823 [-0.006983, +0.008628] | 3/8 |
| full vs base | +0.016565 | +0.010295 | +0.013430 [+0.005931, +0.020929] | 8/8 |
| penalty change | +0.002307 | +0.004637 | +0.003472 [-0.000305, +0.007250] | 7/8 |
| half saving | -0.005229 | -0.002781 | -0.004005 [-0.010520, +0.002511] | 3/8 |

| Seed | Original | Full intact | Weaker intact | Full cut | Weaker cut |
|---|---:|---:|---:|---:|---:|
| 2609 | 3.569879 | 3.561812 | 3.559070 | 3.584130 | 3.570938 |
| 2683 | 3.583726 | 3.563976 | 3.578902 | 3.577119 | 3.589169 |
| 2741 | 3.584281 | 3.572612 | 3.579767 | 3.578968 | 3.583449 |
| 2819 | 3.588777 | 3.576064 | 3.575093 | 3.585648 | 3.590088 |
| 2887 | 3.562469 | 3.551038 | 3.567633 | 3.555806 | 3.569887 |
| 2963 | 3.605357 | 3.598287 | 3.598259 | 3.604015 | 3.601282 |
| 3011 | 3.578451 | 3.574179 | 3.581922 | 3.581519 | 3.583561 |
| 3083 | 3.588282 | 3.555812 | 3.559509 | 3.568838 | 3.566266 |

## Training the simplified source and changing its destinations

These exploratory comparisons reuse the first eight starts. Positive cost is worse than full training. Positive benefit is better than the ungated original. The last three rows measure changes in intact loss.

| Contrast | Python | English | Both [95% interval] | Positive starts |
|---|---:|---:|---:|---:|
| signed intact | +3.658627 | +3.440233 | +3.549430 [+3.538857, +3.560002] | 8/8 |
| signed cut | +3.670205 | +3.453080 | +3.561642 [+3.549948, +3.573337] | 8/8 |
| signed penalty | +0.011578 | +0.012847 | +0.012213 [+0.006690, +0.017736] | 8/8 |
| signed cost | +0.000000 | +0.000000 | +0.000000 [+0.000000, +0.000000] | 0/8 |
| signed benefit | +0.005488 | +0.008068 | +0.006778 [+0.000020, +0.013535] | 7/8 |
| current intact | +3.656689 | +3.438215 | +3.547452 [+3.536845, +3.558059] | 8/8 |
| current cut | +3.666618 | +3.450003 | +3.558311 [+3.547687, +3.568934] | 8/8 |
| current penalty | +0.009929 | +0.011788 | +0.010859 [+0.006115, +0.015603] | 8/8 |
| current cost | -0.001938 | -0.002018 | -0.001978 [-0.006181, +0.002225] | 2/8 |
| current benefit | +0.007425 | +0.010085 | +0.008755 [+0.003618, +0.013893] | 8/8 |
| late intact | +3.656548 | +3.445814 | +3.551181 [+3.541438, +3.560924] | 8/8 |
| late cut | +3.663168 | +3.453826 | +3.558497 [+3.549784, +3.567210] | 8/8 |
| late penalty | +0.006620 | +0.008011 | +0.007316 [+0.003828, +0.010803] | 8/8 |
| late cost | -0.002079 | +0.005582 | +0.001751 [-0.004579, +0.008081] | 4/8 |
| late benefit | +0.007567 | +0.002486 | +0.005026 [+0.001337, +0.008715] | 7/8 |
| current late intact | +3.657207 | +3.444952 | +3.551079 [+3.540086, +3.562073] | 8/8 |
| current late cut | +3.663660 | +3.452235 | +3.557947 [+3.547562, +3.568333] | 8/8 |
| current late penalty | +0.006453 | +0.007283 | +0.006868 [+0.003488, +0.010248] | 8/8 |
| current late cost | -0.001420 | +0.004719 | +0.001650 [-0.001975, +0.005274] | 5/8 |
| current late benefit | +0.006907 | +0.003349 | +0.005128 [+0.000374, +0.009882] | 7/8 |
| interaction | +0.002597 | +0.001155 | +0.001876 [-0.004401, +0.008153] | 4/8 |
| source main | -0.000639 | -0.001440 | -0.001040 [-0.003521, +0.001442] | 2/8 |
| late main | -0.000780 | +0.006159 | +0.002689 [-0.001161, +0.006540] | 6/8 |

| Seed | Four positions, both | Current only, both | Four positions, final | Current only, final |
|---|---:|---:|---:|---:|
| 2039 | 3.547984 | 3.545441 | 3.545698 | 3.547055 |
| 2081 | 3.547193 | 3.548786 | 3.564948 | 3.558038 |
| 2143 | 3.547846 | 3.545333 | 3.550034 | 3.547240 |
| 2203 | 3.576782 | 3.575215 | 3.572984 | 3.578597 |
| 2281 | 3.545764 | 3.542054 | 3.544814 | 3.546347 |
| 2347 | 3.542826 | 3.549408 | 3.545067 | 3.547425 |
| 2417 | 3.532686 | 3.530323 | 3.538424 | 3.532692 |
| 2503 | 3.554357 | 3.543053 | 3.547481 | 3.551242 |

## Second panel with current-token reuse

| Contrast | Python | English | Both [95% interval] | Positive starts |
|---|---:|---:|---:|---:|
| intact | +3.765569 | +3.378767 | +3.572168 [+3.560203, +3.584133] | 8/8 |
| cut | +3.775502 | +3.387323 | +3.581412 [+3.571250, +3.591575] | 8/8 |
| penalty | +0.009933 | +0.008556 | +0.009244 [+0.004417, +0.014071] | 8/8 |
| cost | +0.006315 | -0.000423 | +0.002946 [-0.001784, +0.007675] | 6/8 |
| benefit | +0.010251 | +0.010718 | +0.010485 [+0.002355, +0.018614] | 7/8 |

| Seed | Intact | Penalty | Cost vs full | Benefit vs original |
|---|---:|---:|---:|---:|
| 2609 | 3.555742 | 0.019863 | -0.006071 | 0.014137 |
| 2683 | 3.575584 | 0.014157 | 0.011608 | 0.008142 |
| 2741 | 3.574748 | 0.006523 | 0.002136 | 0.009533 |
| 2819 | 3.581955 | 0.008879 | 0.005890 | 0.006822 |
| 2887 | 3.558524 | 0.004279 | 0.007487 | 0.003945 |
| 2963 | 3.595914 | 0.003460 | -0.002374 | 0.009443 |
| 3011 | 3.578736 | 0.004564 | 0.004557 | -0.000285 |
| 3083 | 3.556143 | 0.012229 | 0.000331 | 0.032140 |
