# Feedback timing test on Gated DeltaNet

Recorded before new training. The previous screen selected this architecture and hybrid recipe. This is a follow-up on the mechanism in small models, with no change to the larger KDA study.

## Primary decision

At step 360 use average Python and English held-out bits per byte, equally weighted. For each of six new seeds (71, 223, 419, 683, 919, 1237) compute control minus late direction-only loss. Require positive lower endpoints of paired two-sided 95% Student t intervals over seeds against **both** the original model and uninterrupted detachment to advance. This is a joint requirement. Also require an advantage over always-on direction and the same number of early direction steps before attributing improvement to delay. A directional explanation requires outperforming late strength alone. Publish individual differences, domain means and uncertainty even when the criteria fail. No choice of a new checkpoint or winning schedule after seeing results. All other contrasts are exploratory.

## Conditions

Use the previous four-layer byte Gated DeltaNet with the same Muon plus AdamW recipe, 128-byte context, batch four, unchanged gradient clipping at one and cosine schedule extended from 288 to 360 updates. The late switches copy the detached model and optimizer after 240 updates. Keep the learned forward gate throughout every gated run. Initial tensors and training examples are matched by seed.

1. Original model without the connection.
2. Keep the forward connection and block its direct return path throughout.
3. Full direct feedback throughout.
4. Direction-only feedback throughout.
5. Direction only in the first 120 steps, followed by blocked feedback. This matches the duration of late direction. Early and late learning rates still differ.
6. Late full feedback.
7. Late direction only, retaining the ordinary first-value gradient norm.
8. Late strength only, retaining the ordinary first-value gradient direction.
9. Adaptive direction. At each step apply the direction rule only when the direct and ordinary activation gradients have positive inner product. Otherwise use the ordinary gradient. This is inspired by gradient similarity for auxiliary losses (Du et al., https://arxiv.org/abs/1812.02224). Here both signals arise from paths within one loss. Record the fraction of active steps.

Record actual first-block QKV weight update norms and clipping by third. Use one centered 129-byte window per newly collected validation document, 256 unique IDs per domain, excluding prior pilot and continuation IDs. Verify the old pilot validation prefix and skip all prior continuation IDs before sampling. Reject duplicate windows and exclude exact matches with the current training pool. Use the same evaluation across arms and seeds. Intervals address training-seed variability conditional on these windows. This screen has limited power and does not isolate timing from the learning-rate schedule or model scale.
