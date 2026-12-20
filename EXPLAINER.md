# Does the backward path matter when a hybrid model reuses early values?

A hybrid language model can give each recurrent layer a copy of the first layer's value vector for the current token. A learned gate decides how much to add or subtract. This costs about 33,000 parameters in a 68M model and adds no persistent generation state. The same connection also sends gradients directly back to the first layer during training.

**The experiment separates those two effects.** Three matched training seeds compare an unmodified local KDA hybrid, a signed gate and the same gate with the direct gradient through the copy blocked. The blocked model can still read the early values and train its gate. Each model sees about 200M training tokens.

| 1K next-token prediction | Mean Python and English bits per byte |
|---|---:|
| Unmodified local KDA | 1.01156 |
| Signed copy with its direct gradient blocked | 1.01281 |
| Static signed gate | 1.00200 |
| Convex interpolation | 1.00095 |
| Nonnegative additive gate | 1.00005 |
| Signed additive gate | **0.99609** |

The signed gate lowered loss by 1.53% across the three seeds. In plain terms, the model needed slightly fewer bits to predict the same text. Three seeds leave uncertainty about future runs. The advantage disappeared when the direct gradient was blocked. Short branches from shared checkpoints also favored restoring gradient direction over changing magnitude alone. These findings point to a training benefit. They leave open how much changes in representation geometry contribute to it.

**Long context requires a separate control.** Giving both models the same fixed attention scaling rule removes much of the apparent gain of the full recipe. At 200M training tokens, signed value reuse still lowered 16K loss by 0.0343 bpb on 18 Python documents and 0.0155 on 19 English documents after excluding exact 129-token matches to the reference archive. The document sample is small and the supplemental English source split needs verification. Exact retrieval remains unreliable.

**Cost and use.** In separate 68M, 1B-token runs the complete recipe used almost the same GPU memory as the KDA baseline and trained about 0.9% slower. Its prediction scores improved. The evidence does not establish a consistent saving in dollars to a quality target or an improvement in software tasks solved.

**Contribution in context.** [Value Residual Learning](https://aclanthology.org/2025.acl-long.1375/), [RWKV-7](https://arxiv.org/abs/2503.14456), [SATFormer](https://arxiv.org/pdf/2605.03953) and [MGVR](https://empero.org/assets/papers/mgvr.pdf) establish related forms of value reuse and gating. [Cerruti and colleagues](https://arxiv.org/pdf/2607.07953#page=11) evaluate routing on DeltaNet and Gated DeltaNet. The contribution here is the matched investigation of signed value reuse and its backward path in a local KDA hybrid, with attention temperature controlled separately. This is a focused prior-work check and makes no priority claim.

[Full paper](paper/anchor_kda.pdf) · [How to check the results](paper/README.md) · [What the evidence supports](paper/KDA_EVIDENCE.md)
