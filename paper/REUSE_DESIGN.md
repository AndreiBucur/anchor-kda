# Does training with a missing shortcut improve the model?

Internal protocol, 13 December 2026. Written before training or scoring these models. The 68M observations motivate this experiment. This is a new small-model transfer test with the same KDA and MLA block implementations, two recipients instead of eight, byte tokens, a smaller batch and a shorter schedule. It cannot confirm the effect at 68M.

Eight new paired seeds (2039, 2081, 2143, 2203, 2281, 2347, 2417, 2503). For each, copy shared initialization from the ungated reference and use identical batches. Fit a width-96 four-layer hybrid with four heads, length 128 and batch size two. Use the small-model Muon/AdamW recipe with norm-one clipping, 240 updates, 32-step warmup and cosine decay. All arms finish, irrespective of intermediate results.

| Arm | Direct training feedback | Scale of the shared value during training |
|---|---|---|
| base | no connection | absent |
| detached | blocked | 1 |
| signed | enabled | 1 |
| missing | enabled | 0 on exactly 25% of sequences and 1 elsewhere |
| blocked_missing | blocked | same 25% mask |
| steady | enabled | constant 0.75 |

For each seed shuffle 120 zeros and 360 ones independently of examples. Use a single multiplier for all recipients, positions and heads of each sequence. Preserve the ordinary computation of the source. There is no inverse rescaling. The steady arm controls for the average multiplier. Evaluate all gated arms at scales 1, 0.5 and 0, including steady at 0.75 as a training-matched diagnostic. One fresh 129-byte window per validation ID, 256 Python and 256 English, disjoint from earlier studies and excluding exact matches to the training byte pool. Equal-weight domain means in bits per target byte (bpb), lower is better. Use paired two-sided 95% Student intervals over training seeds. Report all starts and both domains.

1. Transfer test. Is the deletion penalty (cut minus intact) greater in signed than detached training? Require a positive lower bound. Report intact and cut loss gaps separately, and whether signed beats base intact.
2. Training intervention. Test if missing improves absolute cut loss over signed and retains intact quality. Require a positive lower bound for signed cut minus missing cut AND an upper bound below +0.010 bpb for missing intact minus signed intact. This is a pragmatic tolerance of roughly 0.3% at earlier small-model losses. A smaller cut penalty alone can result from harming intact performance. Require improvement over base and signed with intact inference for a claim of a generally useful training upgrade.
3. Further comparisons are exploratory. Check whether fixed attenuation matches dropout, whether blocking changes the effect and whether the shortcut can be removed entirely and still outperform the ungated model. Compare a 50/50 mixture of intact and deleted use only as a stress test. Avoid pooling across models or ages. No threshold or probability sweep. If there is a trade-off, quantify the break-even failure probability and compare to using the original model.

The two primary questions are separate, with no family-wide confidence guarantee. No external registration. Local CPU study, no cloud charges.
