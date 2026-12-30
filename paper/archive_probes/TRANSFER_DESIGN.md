# Small transfer study

The question is whether a direct first-value gradient helps two different model families when the optimizer also changes to AdamW. These are exploratory byte language models on previously used data. The larger KDA numbers are unsuitable for direct comparison with byte losses.

- Compare a four-layer causal Transformer with learned absolute position embeddings and a four-layer pure gated DeltaNet. Both have width 96 and four heads. Use seeds 42, 137 and 2026. Match initial weights and byte batches within seed. Train on real Python and English from the previous training stream. Evaluate on one 128-byte continuation per packed 200M study example, with equal domain weights.
- The main comparison is signed versus detached at step 288. Compare each against the original baseline as well. If the detachment penalty transfers without a baseline win, that supports a useful path in a gated model but gives no reason to adopt the gate for this setting.
- Compare a nonnegative half-tanh with signed tanh. Both start at zero with unit right derivative. The positive half behaves identically. Negative activations are clamped for the nonnegative variant.
- Test a training-only path. Use the per-head and per-token cosine between the first and later values to weight the returning gradient. Add an exactly zero forward term and match the original activation-gradient norm. At inference remove the route entirely. The main question is whether it improves on baseline across seeds in both families.
- From the same detached checkpoint and optimizer state at step 192, train copies for 96 updates with full, direction-only or magnitude-only restoration. Compare with continued detachment on the identical batches. Require the direction control to beat magnitude and detachment consistently before claiming transfer of the earlier mechanism.
- Report all outcomes. These short runs can reject strong claims about generality. Longer training, new evaluation data and larger models are needed for affirmative claims.

### Optimizer check

After the first Transformer seed began, add a separate replication with the repository's Muon/AdamW optimizer and the same three seeds, shared initialization, samples, schedule shape and number of updates. Use the original Muon learning rates. Repeat baseline, signed, detached and all three interventions. Treat this as a check of the optimizer recipe as a whole. It changes learning rates along with update rules. Omit the backward-only and nonnegative screens from this replication.

### Exploratory follow-up after the first seed

The first AdamW seed had opposite signs on the two families for the training-only path. Add six training-only MuonAdamW runs to test sensitivity to the optimizer recipe without changing the route, seeds, training data or schedules. Keep this follow-up in a separate file and compare it with the original MuonAdamW baselines. This decision came after seeing preliminary results. The nonnegative screen remains AdamW only.
