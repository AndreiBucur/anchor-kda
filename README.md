# AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?

**[Read the paper · 12 pages](paper/anchor_kda.pdf)** · [Three-minute explainer](EXPLAINER.md) · [Results and limitations](paper/KDA_EVIDENCE.md) · [Reproduction guide](paper/README.md) · [LaTeX](paper/anchor_kda.tex)

[Andrei Bucur](https://orcid.org/0009-0007-3257-1579) · Independent research · December 2026

A shortcut lets deeper layers read a value computed by the first layer. During training, the same shortcut lets those layers send feedback directly to the first layer. **Does that feedback help the model learn?**

We trained a 68M-parameter hybrid language model with and without this direct feedback. Both variants could read the same values at identical weights. Both improved on the baseline early in training. By 200M tokens, the advantage had faded when we blocked feedback. With feedback intact, **prediction loss was 1.53% lower than baseline** across three matched seeds.

![Loss difference from baseline at 40M, 120M and 200M tokens. The signed model stays below baseline while the detached model returns to it, both before and after filtering for training overlap.](paper/figures/trajectory.png)

*Lower is better. Thick lines show three-seed means. The right panel excludes evaluation windows containing an exact 129-token match in the reference training archive.* [Window scores](paper/trajectory.json) · [Figure code](paper/trajectory.py)

## The matched experiment

The model uses three Kimi Delta Attention layers for each Multi-Head Latent Attention layer. A learned gate lets each later recurrent layer add or subtract a copy of the first layer’s value. This adds 32,832 parameters and no persistent decode state. The attention cache still grows with context length.

We matched shared initial weights, training batches and learning-rate schedules within each seed. The score is mean bits per byte on 1,024-token windows, weighting Python and English equally.

| Model at 200M training tokens | Bits per byte ↓ | Change from baseline |
|---|---:|---:|
| Baseline without the shortcut | 1.01156 | — |
| Detached · copy available, direct feedback blocked | 1.01281 | +0.00124 |
| **Signed · copy and direct feedback enabled** | **0.99609** | **−0.01548** |

Signed beat both alternatives in each domain on all three seeds. The reduction relative to baseline was **1.56%** after overlap filtering. [Per-seed comparisons](paper/KDA_EVIDENCE.md) · [Training protocol](paper/CONTINUATION_200M.md) · [Other gate designs](paper/option_b_results.json) · [Convex control](paper/convex_200m.json)

## How far does the evidence go?

- **Training duration.** The runs stopped at step 6,103 of 30,517, with the learning rate still at 91.84% of peak. Persistence after cooldown remains open.
- **Gradient direction.** In [short continuations](paper/continuation_results.json) from two training ages, restoring the full gradient’s direction helped more than increasing its magnitude alone. We controlled the activation gradient. The optimizer could still change the parameter update.
- **Long context.** Lower [16K prediction loss](paper/clean_validation_16k.json) did not establish better use of distant information. [Exact retrieval](paper/swla_niah_200m_signed.json) remained near zero.
- **Earlier experiments.** Larger models combined three changes. Their [benchmark and decoding results](paper/KDA_EVIDENCE.md) cannot isolate the effect of this shortcut.

## Check the results

From the repository root with Python 3.11 or newer, run the following in a fresh virtual environment.

```bash
python3 -m pip install -e ".[dev]"
bash scripts/verify_paper.sh
python3 -m pytest -q tests/
```

The offline checks cover all 18 tables, selected numerical claims and both panels of the figure. They use the archived results and require no GPU or weights. Retraining and fresh scoring require external data and checkpoints. See the [evidence index and build instructions](paper/README.md).

## Try the model

The [model factory](anchor_kda.py) defaults to the earlier bundle. The example uses the signed-only architecture with fixed query scaling for evaluation. It runs one decode step with random weights.

```python
import torch
from anchor_kda import create_anchor_kda, FastKDADecoder

model = create_anchor_kda(
    "68m", seed=42, fixed_logn=True,
    overrides={"use_logn_mla": False, "use_householder": False},
).eval()
with torch.inference_mode():
    decoder = FastKDADecoder(model, max_seq_len=16384, absorb_mla=True)
    logits, state, _ = model(torch.randint(0, 50304, (1, 16)))
    cache = decoder.init_state_from_prefill(state)
    next_logits, cache = decoder.step(torch.tensor([42]), cache)
    print(next_logits.shape)
```

Load trained weights before constructing the [decoder](fast_decode.py), which takes a snapshot of the projections. For the matched training procedure, see [model initialization and training](rung2_gpu/run_tier_b.py) and the [gate implementation](rung15/nexus7_kda.py).

## Repository layout

Active Paper 1 artifacts sit alongside preserved historical directories. The `rung1/`, `rung15/`, and `rung2_gpu/` package names are kept intact so SHA-256-pinned evaluation and audit scripts ([`paper/tier_a_causal_suite.py`](paper/tier_a_causal_suite.py), [`output/audit-6533737/`](output/audit-6533737/README.md)) remain directly runnable without altering recorded digests.

| Path | Role |
|---|---|
| [`paper/`](paper/README.md) | 12-page [PDF](paper/anchor_kda.pdf), LaTeX source, [Figure 1](paper/figures/trajectory.png), offline verifiers, committed JSON logs, and archived companion probes ([`paper/archive_probes/`](paper/archive_probes/README.md)) |
| [`anchor_kda.py`](anchor_kda.py), [`fast_decode.py`](fast_decode.py) | Paper model factories (`AnchorKDA`, `AnchorGDN`) and exact fused/absorbed decode engine |
| [`rung2_gpu/`](rung2_gpu/README.md) | GPU training suites (matched 200M controls and earlier Stage 2–5 runs), evaluators, and committed stage logs |
| [`rung15/`](rung15/README.md) | Active core PyTorch modules (`nexus7_kda.py`, `sota_2026_models.py`, `fast_ops.py`, `models.py`, `test_muon_ablation.py`), plus archived early M1 prototypes in [`rung15/archive/`](rung15/archive/README.md) |
| [`rung1/`](rung1/README.md) | Archived local M1 stress tests plus the shared FP32-accumulated `RMSNorm` helper (`rung1/baselines_2026/gated_deltanet.py`) |
| [`output/`](output/README.md) | Frozen pre-revision audit (`audit-6533737/`, `SHA256SUMS`-verified), post-fix numerical replay (`revision-b028f95/`), and archived companion PDFs |
| [`lab/`](lab/README.md) | Chronological research timeline, append-only experiment ledger, and technical notes |
| [`scripts/`](scripts/verify_paper.sh), [`tests/`](tests/) | Offline paper verification entry point (`scripts/verify_paper.sh`) and unit/causality/packaging test suite |
| `bench/`, `baselines/`, [`islands/`](islands/README.md), [`program.md`](program.md) | Frozen Rung-0 synthetic benchmark harness, locked baselines, and early paradigm prototypes that preceded the GPU language-modeling study |

## Citation & License

```bibtex
@misc{bucur2026anchorkda,
  title         = {AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?},
  author        = {Andrei Bucur},
  year          = {2026},
  howpublished  = {Preprint, \url{https://github.com/AndreiBucur/anchor-kda}},
  note          = {ORCID: 0009-0007-3257-1579}
}
```

- **Code & Checkpoints:** [Apache License 2.0](LICENSE)
- **Paper, Figures & Logs (`paper/`, `rung2_gpu/*_results.json`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
