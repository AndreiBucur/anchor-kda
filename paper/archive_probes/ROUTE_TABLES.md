# Supplementary results · 13 December 2026

All entries use bits per target byte. The checkpoint tables condition on fixed weights and give paired document intervals. Each seed column averages both domains equally. Each domain column averages both seeds equally. See the [report](ROUTE_RESULTS.md) for interpretation and exclusions. Unrounded numbers with seed-specific intervals and domains are in the [summary](route_summary.json).

## Extra loss from removing or attenuating the connection

Subtract the blocked model’s intervention cost from the full model’s cost. A positive value means greater reliance under full feedback. Filtered rows remove exact 129-token matches to the training archive.

| Test | 42 | 137 | Python | English | Mean [95% interval] |
|---|---:|---:|---:|---:|---:|
| screen 40 cut | +0.18440 | +0.22556 | +0.28706 | +0.12290 | +0.20498 [+0.14407, +0.28805] |
| screen 40 half | +0.00284 | +0.00736 | +0.00664 | +0.00355 | +0.00510 [+0.00208, +0.00788] |
| screen 40 filtered cut | +0.19194 | +0.23750 | +0.30654 | +0.12290 | +0.21472 [+0.14749, +0.30548] |
| screen 40 filtered half | +0.00296 | +0.00721 | +0.00662 | +0.00355 | +0.00509 [+0.00187, +0.00798] |
| screen 200 cut | +0.22057 | +0.17357 | +0.27148 | +0.12266 | +0.19707 [+0.14600, +0.26595] |
| screen 200 half | +0.01129 | +0.00145 | +0.00912 | +0.00362 | +0.00637 [+0.00341, +0.00950] |
| screen 200 filtered cut | +0.22777 | +0.18246 | +0.28757 | +0.12266 | +0.20511 [+0.14982, +0.27973] |
| screen 200 filtered half | +0.01123 | +0.00095 | +0.00855 | +0.00362 | +0.00609 [+0.00307, +0.00926] |
| confirm 200 cut | +0.18479 | +0.16738 | +0.24053 | +0.11164 | +0.17608 [+0.15666, +0.19793] |
| confirm 200 half | +0.00932 | +0.00456 | +0.01085 | +0.00303 | +0.00694 [+0.00462, +0.00926] |
| confirm 200 filtered cut | +0.18106 | +0.16589 | +0.23610 | +0.11085 | +0.17347 [+0.15264, +0.19795] |
| confirm 200 filtered half | +0.00899 | +0.00482 | +0.01093 | +0.00288 | +0.00690 [+0.00447, +0.00933] |

## Intact and edited loss at 200M on the confirmation panel

| Condition | Full | Blocked | Blocked minus full [95% interval] |
|---|---:|---:|---:|
| Intact | 1.26504 | 1.28128 | +0.01624 [+0.01182, +0.02077] |
| Half | 1.30370 | 1.31301 | +0.00930 [+0.00437, +0.01398] |
| Cut | 1.73693 | 1.57708 | -0.15984 [-0.18010, -0.14136] |
| Keep direction | 1.27609 | 1.28582 | +0.00973 [+0.00516, +0.01425] |
| Keep length | 1.74371 | 1.58112 | -0.16258 [-0.18293, -0.14410] |
| Intact filtered | 1.28666 | 1.30397 | +0.01731 [+0.01270, +0.02203] |
| Half filtered | 1.32552 | 1.33593 | +0.01040 [+0.00565, +0.01512] |
| Cut filtered | 1.75777 | 1.60161 | -0.15617 [-0.17921, -0.13659] |
| Keep direction filtered | 1.29740 | 1.30854 | +0.01114 [+0.00640, +0.01592] |
| Keep length filtered | 1.76456 | 1.60579 | -0.15876 [-0.18153, -0.13904] |

## All eight layers, keep length minus keep direction

| Test | 42 | 137 | Python | English | Mean [95% interval] |
|---|---:|---:|---:|---:|---:|
| confirm 200 full gap | +0.45399 | +0.48124 | +0.64218 | +0.29305 | +0.46762 [+0.42307, +0.52147] |
| confirm 200 blocked gap | +0.27175 | +0.31885 | +0.40826 | +0.18235 | +0.29530 [+0.26645, +0.33007] |
| confirm 200 gap difference | +0.18224 | +0.16239 | +0.23393 | +0.11070 | +0.17231 [+0.15296, +0.19408] |
| confirm 200 filtered full gap | +0.45241 | +0.48190 | +0.64152 | +0.29279 | +0.46715 [+0.41684, +0.52937] |
| confirm 200 filtered blocked gap | +0.27372 | +0.32078 | +0.41179 | +0.18271 | +0.29725 [+0.26487, +0.33737] |
| confirm 200 filtered gap difference | +0.17869 | +0.16112 | +0.22972 | +0.11008 | +0.16990 [+0.14917, +0.19422] |

## Final recipient, angular minus radial loss at equal distance

| Test | 42 | 137 | Python | English | Mean [95% interval] |
|---|---:|---:|---:|---:|---:|
| distance 40 full gap | +0.00270 | +0.00074 | +0.00199 | +0.00144 | +0.00172 [+0.00092, +0.00252] |
| distance 40 blocked gap | +0.00142 | +0.00090 | +0.00139 | +0.00093 | +0.00116 [+0.00054, +0.00179] |
| distance 40 gap difference | +0.00127 | -0.00016 | +0.00060 | +0.00051 | +0.00056 [-0.00011, +0.00122] |
| distance 40 filtered full gap | +0.00280 | +0.00069 | +0.00204 | +0.00144 | +0.00174 [+0.00091, +0.00258] |
| distance 40 filtered blocked gap | +0.00149 | +0.00071 | +0.00127 | +0.00093 | +0.00110 [+0.00044, +0.00175] |
| distance 40 filtered gap difference | +0.00131 | -0.00002 | +0.00078 | +0.00051 | +0.00064 [-0.00005, +0.00133] |
| distance 200 full gap | +0.00145 | +0.00012 | +0.00033 | +0.00123 | +0.00078 [-0.00084, +0.00262] |
| distance 200 blocked gap | +0.00175 | +0.00131 | +0.00195 | +0.00111 | +0.00153 [+0.00022, +0.00286] |
| distance 200 gap difference | -0.00030 | -0.00119 | -0.00161 | +0.00012 | -0.00075 [-0.00206, +0.00070] |
| distance 200 filtered full gap | +0.00128 | +0.00004 | +0.00009 | +0.00123 | +0.00066 [-0.00106, +0.00265] |
| distance 200 filtered blocked gap | +0.00171 | +0.00095 | +0.00156 | +0.00111 | +0.00133 [-0.00001, +0.00275] |
| distance 200 filtered gap difference | -0.00043 | -0.00092 | -0.00147 | +0.00012 | -0.00067 [-0.00208, +0.00080] |

## Small scalar-decay training runs

Positive signs favor the first named training rule. Estimates use paired t intervals across six starts. The interaction is the unclipped feedback benefit minus the clipped benefit.

| Contrast | Python | English | Both [95% interval] | Positive seeds |
|---|---:|---:|---:|---:|
| clip full vs blocked | -0.00738 | -0.00052 | -0.00395 [-0.03485, +0.02695] | 3/6 |
| clip full vs original | +0.00659 | +0.01307 | +0.00983 [-0.01352, +0.03318] | 3/6 |
| clip blocked vs original | +0.01397 | +0.01359 | +0.01378 [-0.00564, +0.03320] | 4/6 |
| free full vs blocked | +0.00558 | -0.00292 | +0.00133 [-0.02966, +0.03232] | 3/6 |
| free full vs original | +0.01321 | -0.00289 | +0.00516 [-0.02113, +0.03145] | 3/6 |
| free blocked vs original | +0.00763 | +0.00003 | +0.00383 [-0.02111, +0.02877] | 4/6 |
| Interaction | +0.01296 | -0.00241 | +0.00528 [-0.04514, +0.05570] | 2/6 |

| Seed | Clipped benefit | Free benefit | Change | Change in Python | Change in English |
|---|---:|---:|---:|---:|---:|
| 157 | +0.003222 | -0.033387 | -0.036609 | -0.047427 | -0.025790 |
| 307 | -0.012615 | -0.028010 | -0.015395 | -0.017222 | -0.013568 |
| 593 | -0.034566 | +0.022916 | +0.057481 | +0.084596 | +0.030367 |
| 827 | +0.046715 | +0.008130 | -0.038585 | -0.046552 | -0.030619 |
| 1151 | -0.029540 | +0.043094 | +0.072634 | +0.084932 | +0.060335 |
| 1543 | +0.003089 | -0.004768 | -0.007857 | +0.019448 | -0.035162 |
