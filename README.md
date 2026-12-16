# AnchorKDA: Gated Value Residuals and Reference-Anchored Log-N Scaling for Hybrid Linear Attention

[![Paper (PDF)](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/anchor_kda.pdf)
[![3-Min Explainer](https://img.shields.io/badge/Explainer-3--Min%20Plain%20English-0284c7.svg)](EXPLAINER.md)
[![Paper (LaTeX)](https://img.shields.io/badge/Paper-arXiv%20LaTeX-b31b1b.svg)](paper/anchor_kda.tex)
[![Technical Report](https://img.shields.io/badge/Read-paper%2FREADME.md-059669.svg)](paper/README.md)
[![Tests](https://img.shields.io/badge/Tests-pytest-2563eb.svg)](tests/)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

[3-minute plain-English explainer](EXPLAINER.md) · [KDA evidence review](paper/KDA_EVIDENCE.md) · [200M matched-init study](paper/RESULTS_200M.md) · [Research timeline and decisions](lab/TIMELINE.md) · [Prior work on value reuse and feedback](paper/FEEDBACK_PRIOR_WORK.md)

**`AnchorKDA`** (and its transfer variant **`AnchorGDN`**) is a **~25-line augmentation** (`+0.026%` to `+0.062%` parameters across `20M–164M` scale, `0` extra persistent state, `-0.3%` to `-1.2%` training throughput delta at `68M–164M`, native to `fla.ops.kda.chunk_kda` and `fla.ops.gated_delta_rule`) for local 3:1 hybrid linear-attention models:

1. **Zero-Init Signed Token-Gated Cross-Layer `v_0` Value Residual** inside recurrent layers (`v = v_raw + tanh(W_v0 h + b_v0) * v0`, `W_v0 = 0, b_v0 = 0` at init; exact step-0 identity; enables both additive anchoring and subtractive updates)
2. **Per-Head Learnable Affine Log-Position Query Scaling** inside sparse full-attention NoPE layers (`+8 / +24 / +48` scalars at `20M / 68M / 164M`, `alpha_h = 0.5` at init; related to SSMax)
3. **Experimental Negative-Eigenvalue Write-Rate Factor** (`beta = 2 * sigmoid(z) ∈ (0, 2)`, bias init `-1.2`; removing it matches LM within `0.0019 bpb` across all 7 horizons)

![Three-Scale Training Study (20M -> 68M -> 164M)](paper/figures/fig1_scaling_law.png)

---

## Headline results

- **Full Official LAMBADA-OpenAI Test Split (`N = 5,153` items, exact McNemar):** `AnchorKDA` improves exact accuracy by **`+2.89 pp`** at `68M s137` (`14.87% → 17.76%`, word PPL `1,388 → 737` [`1.88×`], **`p = 2.27e-12`**) and **`+3.01 pp`** at `164M s42` (`19.12% → 22.12%`, word PPL `545 → 302` [`1.80×`], **`p = 8.88e-12`**).
- **Identical-target evaluation (`16K` fixed-temperature control):** At `164M` on `16K` Code, fixed Log-N improves unmodified `Kimi-KDA` from `0.6129` to `0.5385 bpb`; `AnchorKDA` scores `0.5626` with learned scaling and `0.5249` with the same fixed rule. Full replacement also alters in-range scaling (`68M` `1K` Code rises `0.5459 → 0.5502`), whereas changing only positions beyond `1K` preserves the original `1K` scores. Under common fixed scaling, the `164M` `16K` Code difference has a paired 95% CI of `[−0.0303, +0.0020] bpb` over ten spans.
- **Three-Scale Study (`20M → 68M → 164M`) & Cross-Hybrid Transfer (`AnchorGDN`):** Lowers held-out approximate `bpb` on **28/28** Muon, **7/7** Plain-AdamW, and **7/7** same-pod `AnchorGDN` paired comparisons (**42/42** total; `AnchorGDN` cuts `16K` Code `bpb` by **`-0.1215`**, `0.8194 → 0.6979`).
- **Three-seed matched-init 200M gradient & gate-sign isolation ([`paper/option_b_results.json`](paper/option_b_results.json), [`paper/RESULTS_200M.md`](paper/RESULTS_200M.md)):** Across three independent `68M` seeds (`42, 137, 2026`, `200M` tokens, zero RNG shift), adding the signed `v_0` gate alone cuts average `1K` Python/English loss by **`1.53%`** (`1.01156 → 0.99609 bpb`, `3/3` seeds), a freshly trained static gate captures **`61.8%`** (`1.00200`), a non-negative `half_tanh` gate captures **`74.4%`** (`1.00005`, trailing signed `tanh` on all 3 seeds by `0.00371–0.00432 bpb`; unbounded `ReLU` similarly trails signed `tanh` by `0.00667 bpb` at `40M`), and blocking the direct gradient (`stopgrad`) eliminates the gain on all 3 seeds (`1.01281`). Five-million-token branch switches at `40M` and `195M` show that restoring the direct gradient's *direction* at fixed norm drives the gain, while amplifying norm alone does not.
- **Inference-only decode optimization on NVIDIA RTX 4090 & Apple M1 ([`fast_decode.py`](fast_decode.py), [`paper/decode_bench_cuda.json`](paper/decode_bench_cuda.json)):** On frozen `68M` / `164M` checkpoints (RTX 4090 CUDA `bf16`, FP32 max logit diff `≤ 2.77e-5`, `8/8` argmax match), symmetric projection fusion + host-side Log-N (`fused_0byte`, **0 extra cache bytes**) eliminates `AnchorKDA`'s eager overhead (`164M B=1 16K`: `138.0 → 171.4 tok/s`, `+24.2%`). Exact scalar-factored QK-Norm MLA absorption (`fused_absorbed`, `+3.0%` state) sustains flat batched (`B=16`) `16K` throughput of **`2,830.4 tok/s`** at `164M` (**`5.14×`** faster than eager `550.3 tok/s`, within `0.3%` of `Kimi-KDA`'s `2,839.2 tok/s`) and **`3,263.2 tok/s`** at `68M` (**`2.93×`** faster than eager). Cross-hardware Apple M1 MPS FP16 checks ([`paper/decode_bench.json`](paper/decode_bench.json)) confirm the same `4.2×–5.8×` `16K` speedup.

### Summary Table (Individual Runs; Corpus-Average Approx. `bpb`, Zero-Shot LAMBADA Word PPL & HellaSwag)

| Study / Opt | Model (Seed) | Code `1K` (`t`) | Code `8K` (`t`) | Code `16K` (`t`) | Eng `8K` (`t`) | LAMBADA (`500`) | HellaSwag | State@16K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`20M` Muon** (`300M` tok) | `Kimi-KDA` (`s42`) | `0.7736` | `0.7124` | `0.8621` | `1.2978` | `7.4%` (`8,122`) | `34.8%` | `16.2 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.7653`** (`-8.7`) | **`0.6424`** (`-16.1`) | **`0.7203`** (`-14.3`) | **`1.2485`** (`-19.2`) | **`9.8%`** (`5,367`) | **`35.0%`** | `16.2 MiB` |
| **`68M` AdamW** (`80M` tok) | `Kimi-KDA` (`s42`) | `0.8574` | `0.7460` | `0.8627` | `1.3432` | `4.0%` (`15,944`) | **`31.6%`** | `48.6 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.8330`** (`-21.5`) | **`0.7088`** (`-14.6`) | **`0.7970`** (`-11.6`) | **`1.3137`** (`-26.8`) | **`8.2%`** (`6,908`) | `31.0%` | `48.6 MiB` |
| **`68M` Muon** (`1.0B` tok) | `Transformer++ NoPE` (`s42`) | `0.6597` | `3.1025` | `3.6201` | `2.4177` | `11.8%` (`2,285`) | `35.2%` | `576.0 MiB` |
| | `Qwen-GDN` (`s42`) | `0.6329` | `0.6628` | `0.8194` | `1.1859` | `12.2%` (`1,500`) | `35.6%` | `144.6 MiB` |
| | **`AnchorGDN` (`s42*`)** | `0.6267` | **`0.5861`** | **`0.6979`** | **`1.1464`** | `12.4%` (`1,383`) | `35.2%` | `144.6 MiB` |
| | `Kimi-KDA` (`s42`, ref) | `0.6242` | `0.5522` | `0.6614` | `1.1262` | `13.6%` (`1,322`) | `35.6%` | `48.6 MiB` |
| | `Kimi-KDA` (`s137`) | `0.6250` | `0.5506` | `0.6563` | `1.1245` | `14.4%` (`1,492`) | `35.0%` | `48.6 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.6164`** (`-9.2`) | **`0.5090`** (`-13.2`) | **`0.5730`** (`-11.0`) | **`1.0971`** (`-22.2`) | **`16.4%`** (`628`) | `34.0%` | **`48.6 MiB`** |
| | **`AnchorKDA` (`s137`)** | `0.6167` (`-5.0`) | `0.5136` (`-11.7`) | `0.5872` (`-9.7`) | `1.1027` (`-16.4`) | `15.6%` (`810`) | **`35.8%`** | **`48.6 MiB`** |
| **`164M` Muon** (`1.5B` tok) | `Kimi-KDA` (`s42`) | `0.5465` | `0.4809` | `0.5729` | `1.0571` | `16.6%` (`548`) | **`37.6%`** | `97.3 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.5394`** (`-9.1`) | **`0.4587`** (`-9.4`) | **`0.5304`** (`-8.7`) | **`1.0349`** (`-20.4`) | **`21.0%`** (`295`) | `36.2%` | **`97.3 MiB`** |

*(`*` `AnchorGDN s42` `1.0B` ran on a separate RTX 4090 host; full scope boundaries, negative results—including HellaSwag ties, base-model two-shot NIAH `4K–16K` near-0% exact match and `164M` NLL counterexamples, `S_3` parity-only `33.3%` ceiling, unextended NoPE Transformer++ caveat, and checkpoint provenance—are detailed in [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf) and [`paper/README.md`](paper/README.md).)*

---

## Quick Start (`anchor_kda.py`)

```bash
pip install -e ".[dev]"
```

```python
import torch
from anchor_kda import create_anchor_kda, create_anchor_gdn, FastKDADecoder

model_kda = create_anchor_kda("68m", seed=42)  # exact paper config: 67,643,744 params
model_gdn = create_anchor_gdn("68m", seed=42)  # exact paper config: 66,888,944 params
decoder = FastKDADecoder(model_kda, max_seq_len=16384, absorb_mla=True)  # zero-retraining fast decode

logits, state, _ = model_kda(torch.randint(0, 50304, (1, 16)))  # prefill
fast_state = decoder.init_state_from_prefill(state)
next_logits, fast_state = decoder.step(torch.tensor([42]), fast_state)  # fused MLA-absorbed step (O(1) projection work)
```

---

## Repository Map & Reproduction

- **Paper & Figures:** [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf), [`paper/anchor_kda.tex`](paper/anchor_kda.tex), [`paper/README.md`](paper/README.md), [`paper/KDA_EVIDENCE.md`](paper/KDA_EVIDENCE.md), [`paper/RESULTS_200M.md`](paper/RESULTS_200M.md), [`paper/figures/`](paper/figures/), [`paper/tier_a_causal_suite.py`](paper/tier_a_causal_suite.py), [`paper/tier_a_results.json`](paper/tier_a_results.json), [`paper/continuation_results.json`](paper/continuation_results.json), [`paper/option_b_results.json`](paper/option_b_results.json), [`paper/analyze_mechanisms.py`](paper/analyze_mechanisms.py), [`paper/make_figures.py`](paper/make_figures.py), [`paper/verify_tables.py`](paper/verify_tables.py)
- **Clean Paper Factories & Fast Decode:** [`anchor_kda.py`](anchor_kda.py) (`AnchorKDA`, `AnchorGDN`, `create_anchor_kda`, `create_anchor_gdn`), [`fast_decode.py`](fast_decode.py) (`FastKDADecoder`), [`paper/decode_bench.py`](paper/decode_bench.py), [`paper/decode_bench_cuda.json`](paper/decode_bench_cuda.json), [`paper/decode_bench.json`](paper/decode_bench.json)
- **Core Implementations:** [`rung15/nexus7_kda.py`](rung15/nexus7_kda.py), [`rung15/sota_2026_models.py`](rung15/sota_2026_models.py) (`KimiKDAHybrid`), [`rung2_gpu/peer_models.py`](rung2_gpu/peer_models.py) (`QwenGDNHybrid`, `AnchorGDNHybrid`, `TransformerPP`)
- **Evaluator & GPU Suites:** [`rung2_gpu/gold_eval.py`](rung2_gpu/gold_eval.py), [`rung2_gpu/run_stage2_ablation.py`](rung2_gpu/run_stage2_ablation.py), [`rung2_gpu/run_stage3_chinchilla.py`](rung2_gpu/run_stage3_chinchilla.py), [`rung2_gpu/run_stage4_scaling.py`](rung2_gpu/run_stage4_scaling.py), [`rung2_gpu/run_stage5_qwen_anchor.py`](rung2_gpu/run_stage5_qwen_anchor.py)
- **Raw Aggregate Logs:** [`rung2_gpu/stage2_ablation_results.json`](rung2_gpu/stage2_ablation_results.json), [`rung2_gpu/stage2_nohh_results.json`](rung2_gpu/stage2_nohh_results.json), [`rung2_gpu/stage3_chinchilla_results.json`](rung2_gpu/stage3_chinchilla_results.json), [`rung2_gpu/stage4_scaling_results.json`](rung2_gpu/stage4_scaling_results.json), [`rung2_gpu/stage5_qwen_anchor_results.json`](rung2_gpu/stage5_qwen_anchor_results.json)

```bash
# Run causality, step/seq parity, 68M bf16 stability, and dry-run tests (CPU, ~3 min)
pytest -v tests/

# Regenerate all 5 figures (300 DPI PNG + SVG) and verify Tier A tables and spot-check historical results
python3 paper/make_figures.py
python3 paper/audit_tier_a.py
python3 paper/verify_tables.py
```

---

## Citation & License

```bibtex
@misc{bucur2026anchorkda,
  title         = {AnchorKDA: Gated Value Residuals and Reference-Anchored Log-N Scaling for Hybrid Linear Attention},
  author        = {Andrei Bucur},
  year          = {2026},
  howpublished  = {Preprint, \url{https://github.com/AndreiBucur/anchor-kda}},
  note          = {ORCID: 0009-0007-3257-1579}
}
```

- **Code & Checkpoints:** [Apache License 2.0](LICENSE)
- **Paper, Figures & Logs (`paper/`, `rung2_gpu/*_results.json`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
