# AnchorKDA

**How Direct Gradients Affect Value Reuse in AnchorKDA**<br>
[Andrei Bucur](https://orcid.org/0009-0007-3257-1579) · Independent research · December 2026

[Paper](paper/anchor_kda.pdf) · [Minimal PyTorch example](anchor_kda/minimal.py) · [Evidence and checks](paper/README.md) · [Training](experiments/README.md) · [L4 benchmark](benchmarks/BENCHMARK_L4.md) · [Cite](CITATION.cff)

When a later layer reads a copy of the first layer’s value, the shortcut also carries a gradient back. **Does that feedback help the model learn?** We kept the copy and blocked only its backward path. At 40M tokens, both versions beat the baseline. At 200M, only the version with direct feedback retained a clear advantage.

![The baseline has no shortcut. Signed passes a gated value forward and a direct gradient back. Detached passes the same value forward but blocks the direct gradient.](paper/figures/mechanism.png)

## What changed during training?

We trained a 68M-parameter hybrid with nine Kimi Delta Attention layers and three Multi-Head Latent Attention layers. Within each seed, all variants shared initial backbone weights, training batches and the learning-rate schedule. The copied values add 32,832 gate parameters and no persistent decode state. The attention cache still grows with context length.

| 200M training tokens | Seed 42 | Seed 137 | Seed 2026 | Mean loss ↓ |
|---|---:|---:|---:|---:|
| Baseline · no copy | 1.01069 | 1.01185 | 1.01215 | 1.01156 |
| Detached · copy only | 1.01188 | 1.01240 | 1.01413 | 1.01281 |
| **Signed · copy and feedback** | **0.99541** | **0.99734** | **0.99550** | **0.99609** |

Loss is measured in bits per byte, weighting Python and English equally. Signed reduced loss by **1.53% relative to baseline** and by 0.01672 bits per byte relative to Detached. For Signed minus Detached, the paired 95% interval over validation text is [−0.01783, −0.01566] bits per byte, conditional on these three trained seeds. Runs stopped at step 6,103 of 30,517, with the learning rate still at 91.84% of peak. Persistence through cooldown remains open.

![Signed stays below baseline from 40M to 200M tokens. Detached approaches baseline in both the full and overlap-filtered samples.](paper/figures/trajectory.png)

The right panel excludes any window containing an exact 129-token match in the reference training archive. The reduction relative to baseline was 1.56% on that subset. [Window scores](paper/results/trajectory.json) · [Overlap analysis](paper/results/overlap_audit_exact.json) · [Alternative gates](paper/README.md)

## Try the intervention

From a clean checkout with Python 3.11.4 or newer, install the package and run the CPU demonstration.

```bash
python3 -m pip install -e ".[dev]"
python3 -m anchor_kda.minimal
```

At a gate of −0.5, the two runs print identical values and gate gradients. The source receives an extra −0.5 per channel through the Signed copy. A real model starts with zero gates, so this example sets the gate explicitly to make the difference visible.

```python
copy = source.detach() if detached else source
value = raw + gate_logits.tanh().unsqueeze(-1) * copy
```

[Read the complete example](anchor_kda/minimal.py) · [Inspect the recurrent layer](anchor_kda/layers.py) · [Check the chain rule](tests/test_anchor_numerics.py)

For a full forward pass with random weights, use the matched architecture directly.

```python
import torch
from anchor_kda import create_model

model = create_model(size="68m", variant="signed", seed=42).eval()
with torch.inference_mode():
    logits, state, _ = model(torch.arange(16)[None, :])
    next_logits, state, _ = model(torch.tensor([[16, 17]]), state=state)
print(logits.shape)  # torch.Size([1, 16, 50304])
```

Use `variant="detached"` or `"baseline"` for the two controls. The older `create_anchor_kda` factory defaults to the bundled architecture used in earlier experiments. [Cached decode example](scripts/quickstart.py) · [Matched configurations](experiments/configs/matched.toml)

## What the controls tell us

- **Gradient direction.** In 153-update continuations from two seeds at two checkpoints each, restoring the full gradient’s direction helped in all four comparisons. Matching its norm alone did not. The intervention preserved one norm per microbatch, and each branch inherited the optimizer state of its starting model. The intervention controls an activation gradient. Parameter updates can still differ. [Measurements](paper/results/continuation_results.json)
- **Long context.** Lower 16K loss did not establish better use of distant information. The validation-only panel contained 18 Python and seven English documents. Exact retrieval remained near zero. [Document scores](paper/results/clean_validation_16k.json) · [Retrieval](paper/results/swla_niah_200m_signed.json)
- **Transfer.** Signed reuse beat baseline in five of twelve small-model comparisons, and enabling direct feedback from the start hurt relative to Detached in all six hybrid Muon+AdamW comparisons. [Transfer study](paper/archive_probes/TRANSFER_RESULTS.md)
- **Inference.** On an NVIDIA L4 at batch 16 and 16K, absorbed decoding made the earlier 164M Anchor bundle 4.69× faster than its own eager decoder. The optimized Kimi baseline remained faster. The benchmark excludes long-context prefill. [Protocol, memory and numerical agreement](benchmarks/BENCHMARK_L4.md)

## Verify the paper

```bash
bash scripts/verify_paper.sh
python3 -m pytest -q
```

The first command checks 18 manuscript tables, selected text, the training curves and archived evidence offline. The second runs the implementation tests. [Reviewer guide](paper/README.md) explains the separate verification tests and manuscript build. Training data and weights are external. The [training guide](experiments/README.md) explains how to check for differences from the archived initialization and data. No new training or GPU scoring is needed to check the published summaries.

## Citation

```bibtex
@misc{bucur2026anchorkda,
  title  = {How Direct Gradients Affect Value Reuse in {AnchorKDA}},
  author = {Bucur, Andrei},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/AndreiBucur/anchor-kda}
}
```

Code is released under [Apache 2.0](LICENSE). The manuscript, figures and experiment logs are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
