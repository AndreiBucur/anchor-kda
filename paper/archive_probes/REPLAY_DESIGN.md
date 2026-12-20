# Does recent replay improve repair?

13 December 2026. Recorded before the new fits. The [training-time comparison](REPAIR_AGE_RESULTS.md) reused the first 64 batches for every adapter. At the later checkpoint the missing-input cost had risen and label repair left a larger gap. We test whether the examples chosen for repair explain part of that gap.

## Comparisons

Use all eight saved trajectories, both sites and the same 512 known held-out windows. Keep the 2,304-parameter matrix, frozen backbone, optimizer and 64 update steps from the previous test. Use true labels throughout. At each site fit with the other input missing and with both present. Score both fits under both conditions. Use the same ordered batches in each pair.

- At step 960 compare batches 897–960 with 1–64. Both were already seen by the model.
- At step 240 compare batches 177–240 with 1–64 as a secondary check.
- At step 960 also compare batches 177–240 with 1–64. This keeps both texts identical across ages. Subtract this contrast from the corresponding step-240 contrast. A positive difference means that the relative advantage of 177–240 fades as training continues. It can also reflect a change in the model's response to those texts.
- Use the archived first-batch results. Verify the frozen model's held-out scores and data hashes against the earlier runs. For each block also measure frozen loss on the replay examples before fitting, with and without damage. These in-sample losses are descriptive.

The three new checkpoint and batch combinations give 96 fits. No examples from later steps are sent to an earlier model. The same source pool is sampled with replacement, so separate offsets need not mean different content.

## Outcomes

A repair saving is unadapted loss minus adapted loss at matched access. The primary outcome is the change in that saving under damage for an adapter trained under damage, last minus first at step 960. A positive value also means the remaining gap to the intact teacher decreased. Require a positive lower bound for evidence of improvement. A negative upper bound supports deterioration. Otherwise leave the direction open. Report the residual gap and retain the prior 0.001 bpb upper bound to judge whether the prediction gap is negligible.

To separate a general replay benefit from a repair benefit, compute the advantage of practicing with one input removed over ordinary training, with an input missing at evaluation and again with both present. Interaction equals the former advantage minus the latter. For a benefit specific to repair require positive lower bounds on the primary contrast, the change in missing-input practice advantage and the change in interaction. Report loss after restoration to expose trade-offs. Also check the within-block practice rule from the previous study. Do not equate any finding with a general law of recency.

Use bits per target byte and average the two sites and two domains equally within each training start. Compute paired two-sided 95% Student intervals over eight starts. Report the individual sites, domains, per-start effects and leave-one-start-out ranges. Intervals are unadjusted. This is a paired follow-up on known models and evaluation data. Only the step-960 last-versus-first saving is primary.
