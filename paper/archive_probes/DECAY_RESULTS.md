# Forgetting granularity did not explain the earlier feedback result

**Decision.** Keep the larger run on hold. Changing how finely a head can forget did not reliably change the benefit of restoring direct feedback. The original [68M KDA intervention](../RESULTS_200M.md) remains evidence for that particular model and training regime. This small, controlled comparison cannot attribute it to channel-specific decay.

## Primary result

Restoring the shortcut for the last 80 updates helped three of six seeds with either forgetting rule. Against continued blocking, the scalar model saved 0.92 bits per 1,000 bytes on average. The channel model lost 0.48. The paired difference in benefit was **−1.41 bits per 1,000 bytes**, with a 95% interval from **−8.90 to +6.09**. Channel decay benefited more on two of six seeds. The interval allows effects in both directions. The data do not establish equivalence.

## A separate clue about learning from the start

With scalar decay, allowing direct feedback throughout training raised mean loss by 0.01611 bpb, or about 0.45%, relative to using the same learned connection with its direct feedback blocked. All six seeds lost on the combined endpoint and all six lost on Python. English was split three to three. With channel decay, the combined effect favored full feedback on three seeds and blocking on three. The paired between-model contrast for this secondary comparison was +0.02211 bpb with an interval of [−0.00847, +0.05270]. A clear-looking pattern within one model does not establish a difference between them.

The scalar result echoes the direction of the earlier Muon GDN screens. The [transfer study](TRANSFER_RESULTS.md) found three losses in three seeds and the [timing study](TIMING_RESULTS.md) found five losses in six. Those studies differ in training length, decay predictor and data. Avoid pooling these counts into a single test. Here the always-on and late arms also differ in exposure and optimizer history. This does not isolate a harmful early period.

## The next discriminating test

Global clipping affected roughly 92–97% of final-period updates here. The 68M intervention had no clipping. This is a concrete difference in training conditions, alongside scale, tokenizer, sparse attention and training age. Clipping is a candidate explanation and is untested as a cause. Before a large run, use a small factorial test of clipping threshold and feedback from initialization. Keep batch size and the architecture fixed, include the original and blocked controls, and evaluate on new documents. Track the actual first-layer update direction as well as its size. An unchanged repeat of the decay comparison is low priority.

## What this comparison isolates

The [design](DECAY_DESIGN.md) fixed the test before training. Both models have four recurrent layers, four heads per layer, width 96 and 550,140 parameters. Both learn a connection that lets deeper layers reuse the first layer's value. Both use a shared form of the GDN decay predictor widened to produce 24 candidate rates per head. The KDA-style recurrence uses these 24 rates individually. The GDN-style recurrence applies their geometric mean to every channel of that head. Both apply the same numerical bounds before averaging and use the same chunk kernel. For identical inputs and weights the geometric mean retention is the same. Their learned representations can diverge after training begins.

This controls the number of learned parameters and focuses on how the state decays. It still changes the flexibility of forgetting and how gradients flow through the averaging operation. These models omit the sparse attention layers and tokenizer of the larger hybrid and do not reproduce the released Kimi or Qwen architectures. Every arm has the forward connection. This study cannot measure the benefit of adding that connection to an ungated model.

For each of six fresh seeds, first train with direct feedback blocked or enabled throughout. After update 160, copy the blocked model including Adam moments and Muon momentum. Resume three copies with identical remaining batches. **Late full** restores the whole shortcut gradient. **Late direction** follows the full gradient at the blocked gradient's norm. **Late strength** uses the blocked direction at the full norm. Norms are computed across the minibatch at the first value activation. Global clipping and the optimizer act afterward. The QKV diagnostic measures the actual first-layer projection weight change, including weight decay.

The primary contrast is the decrease in loss from restoring full feedback late in the channel model, minus the same decrease in the scalar model. A positive contrast means the channel model benefited more. A change of sign in two point estimates is insufficient to establish a difference. All other contrasts are exploratory.

## Scope and reproducibility

Each full trajectory has 240 updates with two sequences of 128 bytes. Both models use the same Muon plus AdamW recipe, 32-step warmup factor, cosine decay, clipping threshold of one and FP32 on CPU. This is shorter and uses smaller batches than the [timing study](TIMING_RESULTS.md). The 24 full trajectories and 36 branches add 2,211,840 training byte presentations. All ran locally at $0 GPU rental cost. The training data and 256 evaluation windows per domain are reused from the timing study. Each loss equally weights Python and English. The 65,536 evaluated bytes per arm are development data. They are unsuitable as a fresh publication holdout.

Intervals are two-sided paired Student t intervals across six seeds with five degrees of freedom, conditional on the evaluation data. They assume approximately normal paired differences. Six seeds give limited precision. Interpret secondary intervals descriptively given the number of comparisons. The [literature review](../FEEDBACK_PRIOR_WORK.md) separates earlier work on state decay, temporal credit, and cross-layer value reuse.

The [probe](decay_probe.py) writes per-window scores, hashes and diagnostics to [worker 0](decay_0.json) and [worker 1](decay_1.json). Run `python3 -m paper.archive_probes.decay_results` for the tables or add `--json` for paired estimates. With the local caches, `--check-inputs` rebuilds initialization and batch signatures. The [analysis](decay_results.py) checks matching batches, initializations, branch losses, arm counts and endpoints. The [tests](../../tests/test_decay_probe.py) compare the chunk calculation and its gradients against a sequential recurrence, verify the pooling rule and check exact optimizer replay. Retrain using `python3 -m paper.archive_probes.decay_probe 0 --out /tmp/decay0.json` and `python3 -m paper.archive_probes.decay_probe 1 --out /tmp/decay1.json` with new paths.

## Matched treatment effects

Positive values favor the first feedback rule. For the difference row, positive means a larger benefit under channel decay. All changes are in bits per byte.

| Treatment vs control | Decay | Mean | Paired 95% interval | Positive | Python | English |
|---|---|---:|---:|---:|---:|---:|
| Late full vs Blocked | scalar | +0.000923 | [-0.003976, +0.005822] | 3/6 | +0.000569 | +0.001278 |
| Late full vs Blocked | channel | -0.000484 | [-0.008947, +0.007979] | 3/6 | -0.002956 | +0.001987 |
| Late full vs Blocked | difference | -0.001408 | [-0.008903, +0.006088] | 2/6 | -0.003524 | +0.000709 |
| Late direction vs Blocked | scalar | +0.001565 | [-0.004390, +0.007520] | 5/6 | -0.000660 | +0.003790 |
| Late direction vs Blocked | channel | +0.000515 | [-0.002818, +0.003847] | 3/6 | -0.000294 | +0.001323 |
| Late direction vs Blocked | difference | -0.001050 | [-0.008956, +0.006855] | 2/6 | +0.000366 | -0.002467 |
| Late strength vs Blocked | scalar | +0.001358 | [-0.002731, +0.005448] | 4/6 | +0.002358 | +0.000359 |
| Late strength vs Blocked | channel | +0.000853 | [-0.003433, +0.005138] | 2/6 | -0.000322 | +0.002027 |
| Late strength vs Blocked | difference | -0.000506 | [-0.004866, +0.003855] | 2/6 | -0.002679 | +0.001668 |
| Late direction vs Late strength | scalar | +0.000206 | [-0.004808, +0.005220] | 3/6 | -0.003018 | +0.003430 |
| Late direction vs Late strength | channel | -0.000338 | [-0.004732, +0.004055] | 2/6 | +0.000028 | -0.000704 |
| Late direction vs Late strength | difference | -0.000545 | [-0.008347, +0.007257] | 1/6 | +0.003045 | -0.004135 |
| Always full vs Blocked | scalar | -0.016108 | [-0.026787, -0.005428] | 0/6 | -0.034086 | +0.001870 |
| Always full vs Blocked | channel | +0.006005 | [-0.018990, +0.031001] | 3/6 | +0.000164 | +0.011847 |
| Always full vs Blocked | difference | +0.022113 | [-0.008469, +0.052695] | 4/6 | +0.034249 | +0.009977 |

## Individual paired differences between channel and scalar effects

| Comparison | 103 | 281 | 509 | 761 | 997 | 1429 |
|---|---:|---:|---:|---:|---:|---:|
| Late full vs Blocked | -0.002896 | +0.011120 | -0.008138 | -0.005945 | -0.005168 | +0.002580 |
| Late direction vs Blocked | -0.009088 | +0.002881 | -0.001886 | -0.005330 | -0.004869 | +0.011991 |
| Late strength vs Blocked | -0.002636 | +0.006420 | +0.002491 | -0.002444 | -0.004837 | -0.002027 |
| Late direction vs Late strength | -0.006452 | -0.003539 | -0.004377 | -0.002887 | -0.000033 | +0.014018 |
| Always full vs Blocked | +0.055705 | +0.004080 | -0.012953 | +0.042411 | -0.002268 | +0.045704 |

## Endpoint and final 80 updates

| Decay | Feedback | Loss | Python | English | Clipped | Mean QKV weight update norm |
|---|---|---:|---:|---:|---:|---:|
| scalar | Blocked | 3.618264 | 3.826565 | 3.409962 | 96.7% | 0.069982 |
| scalar | Always full | 3.634372 | 3.860651 | 3.408093 | 94.6% | 0.070076 |
| scalar | Late full | 3.617341 | 3.825996 | 3.408685 | 96.0% | 0.070001 |
| scalar | Late direction | 3.616699 | 3.827225 | 3.406173 | 96.0% | 0.070044 |
| scalar | Late strength | 3.616905 | 3.824207 | 3.409603 | 96.7% | 0.069956 |
| channel | Blocked | 3.628990 | 3.837361 | 3.420619 | 91.7% | 0.070178 |
| channel | Always full | 3.622985 | 3.837197 | 3.408772 | 96.2% | 0.070421 |
| channel | Late full | 3.629474 | 3.840316 | 3.418632 | 92.9% | 0.070132 |
| channel | Late direction | 3.628475 | 3.837654 | 3.419296 | 93.5% | 0.070183 |
| channel | Late strength | 3.628137 | 3.837682 | 3.418592 | 93.5% | 0.070110 |
