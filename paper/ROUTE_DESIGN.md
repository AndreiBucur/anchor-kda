# Feedback, clipping and the learned use of a value residual

Set before training and inspecting new scores on 13 December 2026. Use separate, previously unused evaluation IDs for three investigations. Reconstruct the old pilot validation prefix, pass the previous continuation and timing IDs, and check disjoint IDs and duplicate windows. Each domain supplies 256 centered byte windows for training comparisons, then 48 and 96 centered GPT-2 token windows for checkpoint screening and independent document confirmation. All windows have 128 targets. Average per-window loss in bits per target byte equally across Python and English. Models in the checkpoint tests are fixed. New documents do not provide new training seeds.

## A. Clipping experiment

Keep the previous scalar-decay architecture, 240 updates, batch size two, 128 bytes, the same Muon plus AdamW recipe and learning rates. Use six new seeds (157, 307, 593, 827, 1151, 1543). Within seed use identical initial shared tensors and training batches. Cross global clipping at norm one versus no clipping with the ungated original, the learned connection with its direct gradient blocked, and the same connection with full feedback. Fail on nonfinite gradients. The primary contrast is the change in feedback benefit (blocked loss minus full loss) from removing clipping. A paired two-sided 95% Student interval across seeds wholly above zero would support clipping as a moderator. Report each seed, each domain and both original-model controls. Track the cosine of actual first-block value projection updates between the clipped and unclipped trajectories. These include previous trajectory divergence.

## B. Checkpoint screen

Use verified signed and blocked 68M KDA checkpoints at 40M and 200M tokens for each of seeds 42 and 137. At fixed weights, measure the effect of cutting the extra value input at inference and of halving that input. Keep all other parameters, including the ordinary first-layer path, untouched. The primary comparison is the excess loss from cutting in signed relative to blocked at 200M. A larger penalty suggests reliance on the path. Deleting a path is a distribution shift and cannot by itself explain how much of a training advantage it caused. The 40M result and the smaller perturbation are robustness checks. Report both seeds separately. Use the independent document panel for a follow-up fixed in writing after this screen, without changing these endpoints.

Both investigations are local. This study does not authorize or initiate a large cloud run.
