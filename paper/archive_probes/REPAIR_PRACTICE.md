# Does training with a missing input matter?

Exploratory follow-up, 13 December 2026. Recorded after inspecting partial repair results, before any matched intact-training control. True-label updates helped even with the missing input restored. That observation alone cannot tell us whether ordinary training would have achieved the same recovery.

Replay the same 16 teachers and verify their identity. Use the same two evaluation panels, with eight starts apiece. For each of the two sites train the identical zero-initialized matrix on the identical 64 batches and next-byte labels with **both inputs present**. Change only the presence of the other input during training relative to the existing label fits. Keep the two trained matrices separate. Evaluate each with and without that other input. Retain the same teacher, sites, optimizer, batch order and held-out examples within a pair.

Compute three paired effects in bits per target byte, positive in favor of practicing with the other input removed.

1. With the other input missing at evaluation, subtract the loss of the damage-trained model from the loss of the intact-trained model.
2. Repeat that subtraction with both inputs present at evaluation.
3. Subtract the second contrast from the first. This interaction asks whether the benefit of adapting under damage depends on the state at evaluation.

Also report the saving over no repair from ordinary intact training, at each access. Use separate two-sided paired 95% Student intervals across the eight starts on each panel. Require positive lower bounds for the first contrast and interaction to describe a specific benefit of practicing under damage. A negative upper bound for the second contrast establishes a cost relative to ordinary adaptation after restoration. Require each direction and panel to pass separately for a general statement. Do not equate an inconclusive result with equality. All intervals are unadjusted. This reuses the same data and starts. It is not a new confirmation or a comparison against updating all weights.
