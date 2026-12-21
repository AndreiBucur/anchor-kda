# Feedback changes how much a trained model relies on an early value

13 December 2026 · [Five-page research draft](../../output/pdf/feedback_and_value_reuse.pdf) · [Supplementary tables](ROUTE_TABLES.md) · [Lab timeline](../../lab/TIMELINE.md) · [Literature review](../FEEDBACK_PRIOR_WORK.md)

The model gives eight later layers a shortcut to what the first recurrent layer saw. Both versions have the same shortcut. During training, one version lets those eight layers send corrections straight back through it. The other still learns how to use the shortcut, but the corrections to the first layer travel through the ordinary chain of layers.

**The version with direct feedback predicts better, and removing the shortcut hurts it more.** On 192 confirmation windows after 200M training tokens, its average prediction loss was 1.26504 bits per byte, versus 1.28128 with feedback blocked. That is a 1.27% reduction in loss. After we cut the shortcut, the ranking reversed. Deletion cost 0.47189 versus 0.29581 bits per byte. The difference of 0.17608 had a 95% paired document interval of [0.15666, 0.19793]. This is a sensitivity test. A 60% larger penalty from removing a component is a different quantity from the 1.27% improvement with both models intact.

## Which results survived?

1. **Both training starts and both domains.** The extra deletion costs were 0.18479 [0.16247, 0.21161] for seed 42 and 0.16738 [0.14863, 0.18668] for seed 137. They averaged 0.24053 on Python and 0.11164 on English. This met the confirmation rule. The 96-window screen showed 0.20498 at 40M tokens and 0.19707 at 200M. These are repeated measurements on two trained pairs.
2. **Data overlap.** After removing 12 exact matches to the training archive from the confirmation panel, the effect was 0.17347 [0.15264, 0.19795]. Both seeds still had positive intervals. Distinct repository or document IDs alone failed to exclude duplicate spans. The 17 matched windows across both panels stay in the original estimates and are excluded from the separately labelled sensitivity estimates.
3. **Partial removal.** Halving the shortcut cost only 0.00694 more under full feedback than under blocking. The full model retained a 0.00930 advantage. Halving and deletion imply very different effect sizes. Two strengths cannot locate a threshold.
4. **Direction and length.** In the full-feedback models, keeping the direction of each mixed value while reverting its length raised loss by 0.01105. Keeping its length while reverting its direction raised loss by 0.47867. The analogous penalties under blocking were 0.00454 and 0.29985. These edits differ in size. Neither recovers the full result.
5. **Equal-sized edits.** At the last recipient only, angular edits hurt slightly more than radial ones at both ages in both full-feedback models. At 200M the mean gap of 0.00078 had an interval of [−0.00084, +0.00262]. The signs agree but the size is uncertain. This test changes both the edit size and the number of layers affected. It cannot say which change accounts for the much smaller gap.
6. **Clipping is inconclusive.** With six fresh training seeds, disabling global gradient clipping increased the feedback benefit on only two seeds. The mean interaction was +0.00528 bpb [−0.04514, +0.05570]. Both policies split three wins and three losses for feedback. The previous [six losses under scalar decay](DECAY_RESULTS.md) did not repeat. Despite clipping on 96.6% of steps under the norm limit, average cosine of the actual first value-projection weight updates between the two policies was nearly 1 on step one, 0.413 on steps 2–80 and 0.019 thereafter. This includes accumulated differences in model and optimizer state.

## What this changes

The [earlier switch study](../RESULTS_200M.md) showed that feedback direction mattered during short training branches. These new tests concern reliance after learning. A stronger shortcut deletion effect could reflect larger learned contributions, downstream adaptation, fragility to out-of-distribution edits or a combination. It does not measure the causal fraction of the training gain. It says little about long-distance retrieval. [Existing work](../FEEDBACK_PRIOR_WORK.md) already covers value reuse, signed gates, gradient routes and norm-preserving edits.

A useful check follows from the KDA equation. At fixed queries, keys, decay and write coefficients the zero-initialized memory is linear in all values of a head. Scaling those values by a common positive constant c scales the readout y by c. Head RMS normalization then yields y divided by the square root of mean(y²) + ε/c², times the learned gain. Uniform scaling largely cancels for non-tiny readouts. Per-token changes to length can still reweight history. A [kernel test](../../tests/test_route_probe.py) verifies the constant-gain identity and a time-varying counterexample.

**Next decision.** Prioritize an independently initialized full/blocked pair and a new archive-screened panel before scaling. A useful further control is to match perturbation distances at each recipient separately while holding upstream computation fixed. Keep the $25 run on hold. The present cycle used existing checkpoints and local CPU time with $0 in new rental charges.

## Methods and checks

- **Plans.** The [initial protocol](ROUTE_DESIGN.md) fixed the clipping interaction and the 200M deletion comparison. After reading the 200M screen we wrote the [document confirmation and geometry protocol](ROUTE_CONFIRM.md). After the first confirmation checkpoint we added the [equal-distance control](ROUTE_DISTANCE.md). These are internal notes hashed into each result file. The last test reuses the screening panel and is exploratory.
- **Small model.** Four recurrent layers, scalar decay, 96 channels, 4 heads. Each of six seeds sets the weights and byte batches for the original, blocked and full models with global clipping at norm 1 or infinity. Muon handles matrix updates with momentum 0.95 and AdamW handles the remaining parameters. The 240 updates per arm use batches of two with 128 targets. This totals 2,211,840 target-byte presentations across 36 runs. Repeated examples and paired starts count only once as sources of independent evidence. Seed intervals are two-sided paired Student intervals with five degrees of freedom.
- **Failure log.** The first two workers each completed two original-model runs and reached their first gated run before a shared-weight check rejected the comparison. Gate allocation had shifted the random draws for decay projections. All six attempts were excluded. The corrected original allocates then removes unused gates. The two clipped runs interrupted mid-pair were replayed with identical saved traces to recover the update vectors. All six corrected starts were verified against the batch and parameter hashes and first losses. The three arms gave bitwise identical first-batch logits within each seed. The code now checks this before training.
- **Weights.** SHA-256 verified for all eight archived model files, including uncompressed bytes for the 200M archive. We load weights strictly. The screen compares 39,976,960 and 199,983,104 tokens from the same training trajectories. The ordinary first-layer output and gate parameters remain intact. CPU FP32 uses KDA chunk size 8. On a first window per model we compare intact loss with the original chunk size 64. Running the distance control repeats each screening model’s intact scores exactly. Direct substitution of raw values reproduces zero source scaling on the calibration window.
- **Sampling.** [Data code](route_data.py) replays the original validation prefix and checks all token IDs before advancing through the earlier validation groups. It uses CodeParrot Clean and FineWeb-Edu sample-10BT with the original validation hash. We checked 800 distinct ID hashes across the panels. The English stream had to be stopped after files were written. All panel sizes and digests were verified. Each row represents one central window. The 512 byte windows for small models have no exact matches in their byte training pool. The 288 BPE windows were compared with the full training cache using a [chunked exact scan](route_audit.py). Hash collisions trigger a full token comparison. The [manifest](route_manifest.json) lists matches in zero-based order by screening Python, screening English, confirmation Python, confirmation English. The screen loses 5 Python rows. Confirmation loses 11 Python and 1 English. Near-duplicate or partial overlap is still possible.
- **Inference.** Score 128 next-token targets per window from an empty state. Divide total loss in bits by bytes in those targets, average windows equally within each domain, then give each domain and seed equal weight. For each checkpoint contrast, 10,000 paired percentile bootstrap draws resample within domains, sharing indices across seeds and models. These intervals describe document variability for the fitted models. There are only two training seed pairs. Secondary intervals have no multiplicity correction.
- **Geometry.** The full-vector test modifies the value sent to the recurrent kernel at every recipient. Each layer sees the result of earlier edits. The last-recipient test holds all its inputs equal before the edit. For mixed value m and raw value r let u and v denote their unit directions. Use distance d = min(|‖m‖ − ‖r‖|, ‖m‖ ‖u − v‖). Rotate m toward v with cosine 1 − d²/(2‖m‖²), or move d along its radius toward the length of r. Skip degenerate vectors. Every edit checks deviation from the target distance divided by ‖m‖ to within 0.000002. This matches size within a head and token. It does not match distances between models.

## Reproduction

The archived summaries can be rebuilt from the included JSON without loading model weights. Run these commands from the project root using the lab’s Python environment. The PDF generator uses ReportLab and the Mac’s Arial and Georgia fonts.

```sh
python3 -m paper.archive_probes.route_results
python3 -m paper.archive_probes.route_tables > paper/archive_probes/ROUTE_TABLES.md
python3 -m pytest -q tests/test_route_probe.py
python3 -m paper.archive_probes.route_paper
```

[Clipping run 0](clip_0.json) · [Clipping run 1](clip_1.json) · [Screen](route_screen.json) · [Confirmation](route_confirm.json) · [Equal-distance controls](route_distance.json) · [Summary](route_summary.json) · [Analysis](route_results.py)

For fresh execution, use a separate working copy with the verified pilot, hold200, timing and continuation200 caches in rung2_gpu/runs. Keep the archived JSON. Move the two clipping and three route result files out of the working copy before a full rerun because the probes resume completed work. Raw corpora and training checkpoints remain local. The upstream streams can change, so compare the newly collected panel hashes against the archived manifest. Stop if they differ.

```sh
python3 -m paper.archive_probes.route_data code
python3 -m paper.archive_probes.route_data eng
python3 -m paper.archive_probes.route_audit
python3 -m paper.archive_probes.clip_probe 0
python3 -m paper.archive_probes.clip_probe 1
python3 -m paper.archive_probes.route_probe screen
python3 -m paper.archive_probes.route_probe confirm
python3 -m paper.archive_probes.route_probe distance
python3 -m paper.archive_probes.route_results
```
