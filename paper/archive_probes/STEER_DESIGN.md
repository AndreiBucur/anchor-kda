# Can we choose which recipient depends on a shared value?

13 December 2026. Recorded before the first fit. All fits use the four-layer KDA/MLA hybrid, both trainable recipient gates, the original four-position copy, 240 updates of 256 target bytes, matched initial parameters and input batches, MuonAdamW, scheduling and clipping from the [small hybrid study](REUSE_DESIGN.md). The new seeds are 3163, 3229, 3301, 3373, 3449, 3517, 3581 and 3659. The 512 validation windows are the known Python and English panel from that study. Equal domain weights. The evaluation unit for inference about training variation is the start.

## Methods and controls

- Full and neither allow direct feedback through both copies or neither. Both recipient gates and the ordinary path keep learning.
- Return early and return late allow the gradient into the source through just the named recipient. The other receives the same source with its gradient stopped. These two arms and the first two form a factorial test. All recipients keep the same forward equations.
- Favor early and favor late use full feedback. Add 0.1 times the mean squared gate output at the *other* recipient to ordinary mean cross-entropy in nats. The coefficient is fixed before scoring. The gate penalty also backpropagates into the ordinary hidden state. It is a different intervention from blocking direct feedback.

At evaluation use intact, early input removed, late input removed and both removed. No gate penalties at evaluation. Report absolute losses in bits per byte, top-one accuracy and changes of choice. Report mean squared gate activity on intact inputs as a check. No tuning on evaluation data. Do not select or discard training starts by performance.

## Criteria

Define E and L as loss increase on removing the early or late input alone. For either strategy, compare the early-favored and late-favored versions within seed. Require both E(early-favored) − E(late-favored) and L(late-favored) − L(early-favored) to have positive lower bounds. Report their mean too. These contrasts ask whether changing the assignment moves reliance in both directions. A single smaller removal cost cannot establish redistribution. Call it a reversal only if E exceeds L in the early-favored model and L exceeds E in the late-favored model, with positive lower bounds on both differences.

Both favored versions must also have upper bounds for intact prediction cost versus full below +0.010 bits per byte. This is the earlier pragmatic tolerance. Report whether they pass a stricter +0.005 margin too. The tolerance is large relative to earlier shortcut benefits. It cannot establish exact parity. For a stronger claim of transfer relative to full, separately require the favored site to gain and the discouraged site to lose sensitivity versus full in both versions, each with a positive lower bound in the predicted direction.

Separate robustness check. A reduction in whole-copy dependence without sacrificing quality requires a positive lower bound on both the absolute saving when both inputs are removed and the reduction in both-removed penalty relative to full, plus the same intact tolerance. Report the absolute damaged loss even if the penalty improves. All bounds are paired two-sided 95% Student intervals over eight starts. No multiplicity adjustment. Interpret secondary results as exploratory. No claims of physical storage localization, generality across scales or new training algorithms.
