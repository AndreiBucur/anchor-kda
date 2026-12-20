# AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?

[![Paper (PDF)](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/anchor_kda.pdf)
[![3-Min Explainer](https://img.shields.io/badge/Explainer-3--Min%20Plain%20English-0284c7.svg)](EXPLAINER.md)
[![Paper (LaTeX)](https://img.shields.io/badge/Paper-arXiv%20LaTeX-b31b1b.svg)](paper/anchor_kda.tex)
[![Technical Report](https://img.shields.io/badge/Read-paper%2FREADME.md-059669.svg)](paper/README.md)
[![Tests](https://img.shields.io/badge/Tests-pytest-2563eb.svg)](tests/)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Reusing early values improved prediction only when the direct gradient could flow back through the copy.** In three matched seeds, a signed gate reduced mean Python and English loss by **1.53%**. The baseline and the signed model each trained for 200M tokens at 68M parameters. Detaching the copy left the forward equation intact and removed the gain.

[Paper](paper/anchor_kda.pdf) · [Plain-English explanation](EXPLAINER.md) · [Evidence and limitations](paper/KDA_EVIDENCE.md) · [Reproduction guide](paper/README.md) · [Independent audit](output/audit-6533737/README.md)

## What changed in the model?

For each token, deeper recurrent layers add a learned multiple of the first recurrent layer’s value vector. The gate can add or subtract and starts at zero. At 68M this adds 32,832 parameters and no persistent decode state. The hybrid still caches attention information in proportion to context length.

| Matched training at 68M | Mean bits per byte ↓ | Change from baseline |
|---|---:|---:|
| Local KDA hybrid | 1.01156 | — |
| Signed gate, direct gradient blocked | 1.01281 | +0.00124 |
| Static gate | 1.00200 | −0.00956 |
| Convex interpolation | 1.00095 | −0.01062 |
| Nonnegative gate | 1.00005 | −0.01152 |
| Signed gate | **0.99609** | **−0.01548** |

Differences use unrounded scores. [Training records](paper/option_b_results.json) · [Convex control](paper/convex_200m.json) · [Block bootstrap and filtering](output/audit-6533737/filtered.json)

Excluding every window with an exact 129-token match to the 1.01B-token reference archive gives a **1.56%** reduction. In the 39-document long-context panel, two prefixes matched and no scored target matched. After removing those documents, the signed gate lowered 16K loss by 0.03434 bpb on Python and 0.01545 on English under common fixed query scaling. The document sample is small and the supplemental English split is uncertain.

## What the longer runs measure

The older complete recipe also changes attention temperature and the recurrent write rate. In the 68M, 1B-token pairs it trained about 0.9% slower with nearly identical peak memory. The observed loss improvements have yet to demonstrate consistent dollar savings or better software tasks solved. The archived decode timings use synthetic caches. Unequal cache lifetimes invalidate the earlier peak-memory comparison.

### Summary Table (Individual Runs; Corpus-Average Approx. `bpb`, Zero-Shot LAMBADA Word PPL & HellaSwag)

| Study / Opt | Model (Seed) | Code `1K` (`t`) | Code `8K` (`t`) | Code `16K` (`t`) | Eng `8K` (`t`) | LAMBADA (`500`) | HellaSwag | State@16K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`20M` Muon** (`300M` tok) | `Kimi-KDA` (`s42`) | `0.7736` | `0.7124` | `0.8621` | `1.2978` | `7.4%` (`8,122`) | `34.8%` | `16.2 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.7653`** (`-8.7`) | **`0.6424`** (`-16.1`) | **`0.7203`** (`-14.3`) | **`1.2485`** (`-19.2`) | **`9.8%`** (`5,367`) | **`35.0%`** | `16.2 MiB` |
| **`68M` AdamW** (`80M` tok) | `Kimi-KDA` (`s42`) | `0.8574` | `0.7460` | `0.8627` | `1.3432` | `4.0%` (`15,944`) | **`31.6%`** | `48.6 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.8330`** (`-21.5`) | **`0.7088`** (`-14.6`) | **`0.7970`** (`-11.6`) | **`1.3137`** (`-26.8`) | **`8.2%`** (`6,908`) | `31.0%` | `48.6 MiB` |
| **`68M` Muon** (`1.0B` tok) | `Transformer++ NoPE` (`s42`) | `0.6597` | `3.1025` | `3.6201` | `2.4177` | `11.8%` (`2,285`) | `35.2%` | `576.0 MiB` |
| | `Transformer++ RoPE+YaRN` (`s42*`) | `0.6352` | `0.5815` | `0.6734` | `1.1458` | `15.4%†` (`1,444`) | `34.8%†` | `576.0 MiB` |
| | `Qwen-GDN` (`s42`) | `0.6329` | `0.6628` | `0.8194` | `1.1859` | `12.2%` (`1,500`) | `35.6%` | `144.6 MiB` |
| | **`AnchorGDN` (`s42*`)** | `0.6267` | **`0.5861`** | **`0.6979`** | **`1.1464`** | `12.4%` (`1,383`) | `35.2%` | `144.6 MiB` |
| | `Kimi-KDA` (`s42`, ref) | `0.6242` | `0.5522` | `0.6614` | `1.1262` | `13.6%` (`1,322`) | `35.6%` | `48.6 MiB` |
| | `Kimi-KDA` (`s137`) | `0.6250` | `0.5506` | `0.6563` | `1.1245` | `14.4%` (`1,492`) | `35.0%` | `48.6 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.6164`** (`-9.2`) | **`0.5090`** (`-13.2`) | **`0.5730`** (`-11.0`) | **`1.0971`** (`-22.2`) | **`16.4%`** (`628`) | `34.0%` | **`48.6 MiB`** |
| | **`AnchorKDA` (`s137`)** | `0.6167` (`-5.0`) | `0.5136` (`-11.7`) | `0.5872` (`-9.7`) | `1.1027` (`-16.4`) | `15.6%` (`810`) | **`35.8%`** | **`48.6 MiB`** |
| **`164M` Muon** (`1.5B` tok) | `Kimi-KDA` (`s42`) | `0.5465` | `0.4809` | `0.5729` | `1.0571` | `16.6%` (`548`) | **`37.6%`** | `97.3 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.5394`** (`-9.1`) | **`0.4587`** (`-9.4`) | **`0.5304`** (`-8.7`) | **`1.0349`** (`-20.4`) | **`21.0%`** (`295`) | `36.2%` | **`97.3 MiB`** |

*(`*` `AnchorGDN s42` ran on a separate RTX 4090 host; `Transformer++ RoPE+YaRN s42` trained on an L4 in [`paper/rope_tf_1b.json`](paper/rope_tf_1b.json) with `†` full 5,153-item LAMBADA and 2,000-item custom-prompt HellaSwag; native RoPE without YaRN scores `1.5829` Code 16K / `1.3122` Eng 8K. Full scope boundaries and negative results are detailed in [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf) and [`paper/README.md`](paper/README.md).)*

---

## Quick Start (`anchor_kda.py`)

```bash
pip install -e ".[dev]"
```

```python
import torch
from anchor_kda import create_anchor_kda, FastKDADecoder

# Signed-only training configuration, with fixed scaling enabled for evaluation.
# This example initializes random weights. Load compatible trained weights before decoding.
model = create_anchor_kda(
    "68m", seed=42, fixed_logn=True,
    overrides={"use_logn_mla": False, "use_householder": False},
).eval()
with torch.inference_mode():
    decoder = FastKDADecoder(model, max_seq_len=16384, absorb_mla=True)
    logits, state, _ = model(torch.randint(0, 50304, (1, 16)))
    cache = decoder.init_state_from_prefill(state)
    next_logits, cache = decoder.step(torch.tensor([42]), cache)
```

For the matched training arm omit `fixed_logn=True` during training. For older complete-recipe checkpoints, `create_anchor_kda("68m")` retains learned scaling and the wider write rate. Load weights before constructing the decoder, which snapshots projections. Absorption removes repeated projection work. Attention still scans cached positions.

---

## Repository Map & Reproduction

- **Paper, Figures & Audited JSONs:** [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf), [`paper/anchor_kda.tex`](paper/anchor_kda.tex), [`paper/README.md`](paper/README.md), [`paper/KDA_EVIDENCE.md`](paper/KDA_EVIDENCE.md), [`paper/RESULTS_200M.md`](paper/RESULTS_200M.md), [`paper/figures/`](paper/figures/), [`paper/make_figures.py`](paper/make_figures.py), [`paper/verify_tables.py`](paper/verify_tables.py), [`paper/tier_a_results.json`](paper/tier_a_results.json), [`paper/option_b_results.json`](paper/option_b_results.json), [`paper/convex_200m.json`](paper/convex_200m.json), [`paper/rope_tf_1b.json`](paper/rope_tf_1b.json), [`paper/factorial_2x2_200m.json`](paper/factorial_2x2_200m.json), [`paper/v0_mechanism_200m.json`](paper/v0_mechanism_200m.json), [`paper/clean_single_doc_68m_164m.json`](paper/clean_single_doc_68m_164m.json), [`paper/zeroshot_eval.json`](paper/zeroshot_eval.json), [`paper/swla_niah.json`](paper/swla_niah.json), [`paper/overlap_audit_exact.json`](paper/overlap_audit_exact.json), [`paper/overlap_audit.json`](paper/overlap_audit.json)
- **Archived Companion Small-Model Probes:** [`paper/archive_probes/`](paper/archive_probes/) (exploratory small-model feedback, routing, steering, repair, and replay companion studies; verified by [`paper/verify_feedback.py`](paper/verify_feedback.py))
- **Clean Paper Factories & Fast Decode:** [`anchor_kda.py`](anchor_kda.py) (`AnchorKDA`, `AnchorGDN`, `create_anchor_kda`, `create_anchor_gdn`), [`fast_decode.py`](fast_decode.py) (`FastKDADecoder`), [`paper/decode_bench.py`](paper/decode_bench.py), [`paper/decode_bench_cuda.json`](paper/decode_bench_cuda.json), [`paper/decode_bench.json`](paper/decode_bench.json)
- **Core Implementations:** [`rung15/nexus7_kda.py`](rung15/nexus7_kda.py), [`rung15/sota_2026_models.py`](rung15/sota_2026_models.py) (`KimiKDAHybrid`), [`rung2_gpu/peer_models.py`](rung2_gpu/peer_models.py) (`QwenGDNHybrid`, `AnchorGDNHybrid`, `TransformerPP`)
- **Evaluator & GPU Suites:** [`rung2_gpu/gold_eval.py`](rung2_gpu/gold_eval.py), [`rung2_gpu/run_stage2_ablation.py`](rung2_gpu/run_stage2_ablation.py), [`rung2_gpu/run_stage3_chinchilla.py`](rung2_gpu/run_stage3_chinchilla.py), [`rung2_gpu/run_stage4_scaling.py`](rung2_gpu/run_stage4_scaling.py), [`rung2_gpu/run_stage5_qwen_anchor.py`](rung2_gpu/run_stage5_qwen_anchor.py)
- **Raw Aggregate Logs:** [`rung2_gpu/stage2_ablation_results.json`](rung2_gpu/stage2_ablation_results.json), [`rung2_gpu/stage2_nohh_results.json`](rung2_gpu/stage2_nohh_results.json), [`rung2_gpu/stage3_chinchilla_results.json`](rung2_gpu/stage3_chinchilla_results.json), [`rung2_gpu/stage4_scaling_results.json`](rung2_gpu/stage4_scaling_results.json), [`rung2_gpu/stage5_qwen_anchor_results.json`](rung2_gpu/stage5_qwen_anchor_results.json)

```bash
bash scripts/verify_paper.sh
python3 -m pytest -q tests/
```

The offline checks use committed evidence. See [the reproduction guide](paper/README.md) for GPU, checkpoint, figure and archive requirements.

---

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
