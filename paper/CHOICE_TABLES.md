# Shortcut deletion and the next predicted token

[Results](CHOICE_RESULTS.md) · [Design](CHOICE_DESIGN.md) · [Training-time contrast](CHOICE_TIME.md)

All rates use percentages. Differences of rates use percentage points. Loss and its components use bits per decoded target byte. Each document has 128 targets. The uncertainty intervals resample documents within each domain, keeping the two training pairs fixed. All reported intervals are unadjusted.

## Confirmation · 200M training tokens

Python windows 85, English windows 95. Excess means full minus blocked.

| Quantity | Full, 95% interval | Blocked, 95% interval | Excess, 95% interval |
|---|---:|---:|---:|
| Intact top one | +48.21340 [+46.75683, +49.61156] | +47.82399 [+46.37940, +49.20971] | +0.38942 [+0.14802, +0.63069] |
| Half-strength top one | +47.37398 [+45.87811, +48.80987] | +47.17831 [+45.72026, +48.57684] | +0.19568 [-0.07123, +0.45339] |
| Removed top one | +38.94181 [+37.19708, +40.62902] | +42.02121 [+40.38601, +43.61132] | -3.07941 [-3.53667, -2.64184] |
| Accuracy loss | +9.27160 [+8.44797, +10.14273] | +5.80278 [+5.25686, +6.38328] | +3.46882 [+2.97722, +3.99008] |
| Accuracy loss at half | +0.83942 [+0.62850, +1.05638] | +0.64568 [+0.46318, +0.82878] | +0.19374 [-0.04837, +0.44276] |
| Changed choice | +39.59256 [+38.13887, +41.12208] | +33.11980 [+31.90209, +34.42362] | +6.47277 [+5.90380, +7.03887] |
| Changed choice at half | +14.43825 [+13.87528, +15.04174] | +13.83417 [+13.29526, +14.40597] | +0.60408 [+0.18357, +1.02337] |
| Loss increase | +0.47111 [+0.42066, +0.53381] | +0.29764 [+0.26517, +0.33786] | +0.17347 [+0.15264, +0.19795] |
| Loss increase at half | +0.03886 [+0.03463, +0.04325] | +0.03196 [+0.02844, +0.03558] | +0.00690 [+0.00447, +0.00933] |
| Changed choice contribution | +0.37625 [+0.32787, +0.43663] | +0.20683 [+0.17850, +0.24337] | +0.16942 [+0.14738, +0.19601] |
| Unchanged choice contribution | +0.09486 [+0.08909, +0.10064] | +0.09080 [+0.08444, +0.09783] | +0.00405 [-0.00172, +0.00945] |
| Curvature | +0.19670 [+0.17386, +0.22553] | +0.11686 [+0.10264, +0.13549] | +0.07983 [+0.07022, +0.09097] |
| Log-loss term | +0.12472 [+0.11037, +0.14245] | +0.08094 [+0.07188, +0.09233] | +0.04378 [+0.03769, +0.05098] |
| Path term | +0.07198 [+0.06302, +0.08330] | +0.03592 [+0.03033, +0.04344] | +0.03606 [+0.03194, +0.04054] |

### Extra accuracy loss from deletion by pair and domain

| Pair | Python | English | Average, 95% interval |
|---|---:|---:|---:|
| 42 | +3.6581 | +3.0921 | +3.37510 [+2.78441, +3.97930] |
| 137 | +3.7040 | +3.4211 | +3.56255 [+2.95665, +4.18974] |
| mean | +3.6811 | +3.2566 | +3.46882 [+2.97722, +3.99008] |

### Transition shares and loss contributions

| Transition | Full share | Blocked share | Full loss | Blocked loss | Excess loss |
|---|---:|---:|---:|---:|---:|
| retained | +36.40032 | +39.46969 | +0.03236 | +0.04058 | -0.00822 |
| lost | +11.81308 | +8.35430 | +0.24315 | +0.13152 | +0.11163 |
| gained | +2.54148 | +2.55152 | -0.00625 | -0.00613 | -0.00011 |
| same wrong | +24.00711 | +27.41051 | +0.06250 | +0.05022 | +0.01227 |
| changed wrong | +25.23800 | +22.21399 | +0.13935 | +0.08145 | +0.05790 |

On positions with the same incorrect prediction before and after deletion, mean top probability changed as follows. The subset is specific to each model.

- Full feedback went from 32.543% to 26.663%.
- Blocked feedback went from 32.291% to 26.838%.

## Screen · 40M training tokens

Python windows 43, English windows 48. Excess means full minus blocked.

| Quantity | Full, 95% interval | Blocked, 95% interval | Excess, 95% interval |
|---|---:|---:|---:|
| Intact top one | +45.21976 [+43.03743, +47.21075] | +45.01698 [+42.77106, +47.10752] | +0.20279 [-0.12388, +0.53364] |
| Half-strength top one | +44.71559 [+42.52802, +46.73562] | +44.60213 [+42.36320, +46.67339] | +0.11346 [-0.24301, +0.48318] |
| Removed top one | +38.68219 [+36.12097, +41.01469] | +41.63667 [+39.31133, +43.79829] | -2.95448 [-3.44419, -2.48664] |
| Accuracy loss | +6.53757 [+5.78300, +7.34958] | +3.38031 [+2.91833, +3.86888] | +3.15727 [+2.58571, +3.74000] |
| Accuracy loss at half | +0.50418 [+0.26230, +0.74359] | +0.41485 [+0.17969, +0.64718] | +0.08933 [-0.19797, +0.38259] |
| Changed choice | +37.88788 [+35.73234, +40.39810] | +29.52048 [+28.03916, +31.23468] | +8.36740 [+7.37711, +9.48212] |
| Changed choice at half | +13.94526 [+13.25152, +14.66056] | +12.86063 [+12.24923, +13.50195] | +1.08463 [+0.47928, +1.68583] |
| Loss increase | +0.42269 [+0.32214, +0.55934] | +0.20797 [+0.17339, +0.25426] | +0.21472 [+0.14749, +0.30548] |
| Loss increase at half | +0.02900 [+0.02544, +0.03266] | +0.02391 [+0.02050, +0.02788] | +0.00509 [+0.00187, +0.00798] |
| Changed choice contribution | +0.32475 [+0.22828, +0.45785] | +0.12517 [+0.09946, +0.15964] | +0.19958 [+0.12747, +0.29781] |
| Unchanged choice contribution | +0.09794 [+0.09035, +0.10633] | +0.08280 [+0.07253, +0.09569] | +0.01514 [+0.00477, +0.02334] |
| Curvature | +0.18235 [+0.13370, +0.24926] | +0.08007 [+0.06534, +0.09986] | +0.10227 [+0.06790, +0.14953] |
| Log-loss term | +0.10880 [+0.07883, +0.15040] | +0.05362 [+0.04474, +0.06561] | +0.05518 [+0.03400, +0.08506] |
| Path term | +0.07355 [+0.05461, +0.09918] | +0.02645 [+0.02038, +0.03440] | +0.04709 [+0.03381, +0.06516] |

### Extra accuracy loss from deletion by pair and domain

| Pair | Python | English | Average, 95% interval |
|---|---:|---:|---:|
| 42 | +3.5065 | +2.4089 | +2.95770 [+2.25990, +3.67502] |
| 137 | +3.6701 | +3.0436 | +3.35684 [+2.68005, +4.05161] |
| mean | +3.5883 | +2.7262 | +3.15727 [+2.58571, +3.74000] |

### Transition shares and loss contributions

| Transition | Full share | Blocked share | Full loss | Blocked loss | Excess loss |
|---|---:|---:|---:|---:|---:|
| retained | +36.17757 | +39.32396 | +0.02141 | +0.02616 | -0.00475 |
| lost | +9.04219 | +5.69302 | +0.16351 | +0.06057 | +0.10295 |
| gained | +2.50462 | +2.31271 | -0.00907 | -0.00687 | -0.00221 |
| same wrong | +25.93455 | +31.15556 | +0.07653 | +0.05664 | +0.01989 |
| changed wrong | +26.34107 | +21.51475 | +0.17031 | +0.07147 | +0.09884 |

On positions with the same incorrect prediction before and after deletion, mean top probability changed as follows. The subset is specific to each model.

- Full feedback went from 30.177% to 31.198%.
- Blocked feedback went from 30.126% to 28.026%.

## Screen · 200M training tokens

Python windows 43, English windows 48. Excess means full minus blocked.

| Quantity | Full, 95% interval | Blocked, 95% interval | Excess, 95% interval |
|---|---:|---:|---:|
| Intact top one | +48.78422 [+46.55458, +50.80572] | +48.26774 [+46.07510, +50.24892] | +0.51648 [+0.14705, +0.88867] |
| Half-strength top one | +47.85014 [+45.62552, +49.87089] | +47.78845 [+45.65164, +49.76032] | +0.06170 [-0.25476, +0.38714] |
| Removed top one | +39.59280 [+36.93752, +41.99412] | +42.89409 [+40.36107, +45.18258] | -3.30129 [-3.85667, -2.78810] |
| Accuracy loss | +9.19142 [+8.27062, +10.19241] | +5.37365 [+4.68182, +6.12226] | +3.81777 [+3.19057, +4.46714] |
| Accuracy loss at half | +0.93407 [+0.65113, +1.21985] | +0.47929 [+0.20799, +0.75911] | +0.45478 [+0.10873, +0.79147] |
| Changed choice | +39.61011 [+37.38606, +42.16152] | +33.19565 [+31.20967, +35.57146] | +6.41446 [+5.53963, +7.32934] |
| Changed choice at half | +14.15940 [+13.36167, +14.97501] | +13.28948 [+12.51636, +14.11324] | +0.86992 [+0.27215, +1.45728] |
| Loss increase | +0.54244 [+0.40908, +0.72608] | +0.33732 [+0.25604, +0.44932] | +0.20511 [+0.14982, +0.27973] |
| Loss increase at half | +0.03743 [+0.03203, +0.04338] | +0.03135 [+0.02703, +0.03591] | +0.00609 [+0.00307, +0.00926] |
| Changed choice contribution | +0.44317 [+0.32092, +0.61305] | +0.24321 [+0.16787, +0.34924] | +0.19996 [+0.14954, +0.26635] |
| Unchanged choice contribution | +0.09926 [+0.08400, +0.12304] | +0.09411 [+0.08526, +0.10499] | +0.00515 [-0.00554, +0.02084] |
| Curvature | +0.23378 [+0.17048, +0.32149] | +0.13731 [+0.09974, +0.19018] | +0.09647 [+0.07009, +0.13225] |
| Log-loss term | +0.14096 [+0.10618, +0.18914] | +0.09154 [+0.06926, +0.12303] | +0.04943 [+0.03644, +0.06685] |
| Path term | +0.09282 [+0.06404, +0.13267] | +0.04578 [+0.03009, +0.06735] | +0.04704 [+0.03332, +0.06557] |

### Extra accuracy loss from deletion by pair and domain

| Pair | Python | English | Average, 95% interval |
|---|---:|---:|---:|
| 42 | +5.0145 | +3.5319 | +4.27322 [+3.44995, +5.11750] |
| 137 | +3.3067 | +3.4180 | +3.36233 [+2.53432, +4.21910] |
| mean | +4.1606 | +3.4749 | +3.81777 [+3.19057, +4.46714] |

### Transition shares and loss contributions

| Transition | Full share | Blocked share | Full loss | Blocked loss | Excess loss |
|---|---:|---:|---:|---:|---:|
| retained | +36.99185 | +40.24109 | +0.03201 | +0.03972 | -0.00771 |
| lost | +11.79237 | +8.02664 | +0.25416 | +0.13570 | +0.11846 |
| gained | +2.60095 | +2.65299 | -0.00662 | -0.00600 | -0.00062 |
| same wrong | +23.39804 | +26.56326 | +0.06726 | +0.05439 | +0.01286 |
| changed wrong | +25.21679 | +22.51601 | +0.19564 | +0.11352 | +0.08212 |

On positions with the same incorrect prediction before and after deletion, mean top probability changed as follows. The subset is specific to each model.

- Full feedback went from 32.005% to 26.715%.
- Blocked feedback went from 32.281% to 26.710%.

## Screen, paired change · 200M minus 40M

Python windows 43, English windows 48. Excess means full minus blocked.

| Quantity | Full, 95% interval | Blocked, 95% interval | Excess, 95% interval |
|---|---:|---:|---:|
| Intact top one | +3.56445 [+3.06632, +4.10243] | +3.25076 [+2.68847, +3.84342] | +0.31369 [-0.18728, +0.81431] |
| Half-strength top one | +3.13456 [+2.65081, +3.63760] | +3.18632 [+2.67494, +3.71454] | -0.05176 [-0.46605, +0.38173] |
| Removed top one | +0.91061 [+0.49311, +1.31779] | +1.25742 [+0.70649, +1.83202] | -0.34681 [-0.88214, +0.20527] |
| Accuracy loss | +2.65385 [+2.11796, +3.21443] | +1.99334 [+1.37759, +2.61280] | +0.66050 [-0.08081, +1.39827] |
| Accuracy loss at half | +0.42990 [+0.09385, +0.76100] | +0.06444 [-0.31256, +0.44750] | +0.36545 [-0.09426, +0.79725] |
| Changed choice | +1.72223 [+0.88865, +2.55374] | +3.67517 [+2.71800, +4.75659] | -1.95294 [-3.19234, -0.82090] |
| Changed choice at half | +0.21414 [-0.42186, +0.83530] | +0.42885 [-0.22881, +1.10567] | -0.21471 [-0.97978, +0.54251] |
| Loss increase | +0.11975 [+0.08348, +0.16785] | +0.12935 [+0.08084, +0.19565] | -0.00960 [-0.03343, +0.01041] |
| Loss increase at half | +0.00844 [+0.00472, +0.01247] | +0.00744 [+0.00427, +0.01066] | +0.00100 [-0.00293, +0.00541] |
| Changed choice contribution | +0.11843 [+0.08859, +0.15846] | +0.11804 [+0.06702, +0.19008] | +0.00038 [-0.03612, +0.02949] |
| Unchanged choice contribution | +0.00132 [-0.01206, +0.02087] | +0.01131 [+0.00069, +0.01986] | -0.00999 [-0.02448, +0.00929] |
| Curvature | +0.05144 [+0.03533, +0.07297] | +0.05724 [+0.03368, +0.09036] | -0.00580 [-0.01986, +0.00498] |
| Log-loss term | +0.03216 [+0.02627, +0.03985] | +0.03792 [+0.02416, +0.05743] | -0.00575 [-0.01885, +0.00399] |
| Path term | +0.01927 [+0.00805, +0.03537] | +0.01933 [+0.00913, +0.03326] | -0.00005 [-0.00510, +0.00516] |

### Extra accuracy loss from deletion by pair and domain

| Pair | Python | English | Average, 95% interval |
|---|---:|---:|---:|
| 42 | +1.5080 | +1.1230 | +1.31552 [+0.47536, +2.18195] |
| 137 | -0.3634 | +0.3743 | +0.00549 [-1.03978, +1.06069] |
| mean | +0.5723 | +0.7487 | +0.66050 [-0.08081, +1.39827] |
