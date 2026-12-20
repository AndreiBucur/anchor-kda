# AnchorKDA: Gated Value Residuals and Reference-Anchored Log-N Scaling for Hybrid Linear Attention

[![Paper (PDF)](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/anchor_kda.pdf)
[![3-Min Explainer](https://img.shields.io/badge/Explainer-3--Min%20Plain%20English-0284c7.svg)](EXPLAINER.md)
[![Paper (LaTeX)](https://img.shields.io/badge/Paper-arXiv%20LaTeX-b31b1b.svg)](paper/anchor_kda.tex)
[![Technical Report](https://img.shields.io/badge/Read-paper%2FREADME.md-059669.svg)](paper/README.md)
[![Tests](https://img.shields.io/badge/Tests-pytest-2563eb.svg)](tests/)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

[Paper PDF](paper/anchor_kda.pdf) · [3-minute plain-English explainer](EXPLAINER.md) · [KDA evidence review](paper/KDA_EVIDENCE.md) · [200M matched-init study](paper/RESULTS_200M.md) · [Research timeline](lab/TIMELINE.md) · [Prior work](paper/FEEDBACK_PRIOR_WORK.md)

> **Start Here (Core Paper & Reproduction):**
> - **Main Paper:** [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf) ([LaTeX source](paper/anchor_kda.tex), 26 pp., 6 figures in [`paper/figures/`](paper/figures/))
> - **Core Code:** [`anchor_kda.py`](anchor_kda.py) (`create_anchor_kda`, `create_anchor_gdn`), [`fast_decode.py`](fast_decode.py) (`FastKDADecoder`), [`rung15/nexus7_kda.py`](rung15/nexus7_kda.py), [`rung2_gpu/peer_models.py`](rung2_gpu/peer_models.py)
> - **Verify All Tables, Figures & Tests Locally (CPU, no GPU or `.pt` weights required):**
>   ```bash
>   pip install -e ".[dev]"
>   python3 paper/verify_tables.py && python3 paper/audit_tier_a.py && pytest -v tests/
>   ```

**`AnchorKDA`** (and its transfer variant **`AnchorGDN`**) is a **~25-line augmentation** (`+0.026%` to `+0.062%` parameters across `20M–164M` scale, `0` extra persistent state, `-0.3%` to `-1.2%` training throughput delta at `68M–164M`, native to `fla.ops.kda.chunk_kda` and `fla.ops.gated_delta_rule`) for local 3:1 hybrid linear-attention models:

1. **Zero-Init Signed Token-Gated Cross-Layer `v_0` Value Residual** inside recurrent layers (`v = v_raw + tanh(W_v0 h + b_v0) * v0`, `W_v0 = 0, b_v0 = 0` at init; exact step-0 identity; enables both additive anchoring and subtractive updates)
2. **Per-Head Learnable Affine Log-Position Query Scaling** inside sparse full-attention NoPE layers (`+8 / +24 / +48` scalars at `20M / 68M / 164M`, `alpha_h = 0.5` at init; related to SSMax)
3. **Experimental Negative-Eigenvalue Write-Rate Factor** (`beta = 2 * sigmoid(z) ∈ (0, 2)`, bias init `-1.2`; removing it matches LM within `0.0019 bpb` across all 7 horizons)

![Three-Scale Training Study (20M -> 68M -> 164M)](paper/figures/fig1_scaling_law.png)

---

## Headline results

- **Standardized Zero-Shot Suite, Full LAMBADA-OpenAI & Param-Matched RoPE+YaRN Transformer++ ([`paper/zeroshot_eval.json`](paper/zeroshot_eval.json), [`paper/tier_a_results.json`](paper/tier_a_results.json), [`paper/rope_tf_1b.json`](paper/rope_tf_1b.json)):** `AnchorKDA` cuts out-of-distribution **WikiText-103** perplexity by **`-5.45%`** (`63.75 → 60.28`, `68M`) and **`-5.41%`** (`48.70 → 46.07`, `164M`), improves all 5,153 **LAMBADA-OpenAI** test items by **`+2.89 pp`** at `68M s137` (`14.87% → 17.76%`, `p = 2.27e-12`) and **`+3.01 pp`** at `164M s42` (`19.12% → 22.12%`, `p = 8.88e-12`), raises 68M **PIQA** (`+2.45 pp`, `p = 0.0048`) and standard-prompt **HellaSwag (2K)** (`+2.45 pp`, `p = 0.0014`) with positive 164M trends (`+0.60 / +0.95 pp`), and ties on **ARC-Easy** and **WinoGrande**. Against a param-matched `68M` `1.0B`-token **Transformer++ (RoPE + YaRN)** baseline (`576.0 MiB` vs `48.6 MiB` `16K` state, `11.8×`), `68M AnchorKDA` leads across the board: **`-15.0%`** WikiText-103 PPL (`60.28` vs `70.93`), **`+2.31 pp`** full LAMBADA (`17.76%` vs `15.45%`; `737` vs `1,444` PPL), higher PIQA/HellaSwag/ARC-E, and **`-0.0756 bpb`** (`0.5667` vs `0.6423`) / **`-0.0568 bpb`** (`1.3490` vs `1.4058`) on strictly `0%`-overlap single-doc `16K` Code / English.
- **Zero-Overlap Single-Document `1K→16K`, 3-Seed Clean `2×2` Factorial & SWLA+Log-N ([`paper/clean_single_doc_68m_164m.json`](paper/clean_single_doc_68m_164m.json), [`paper/factorial_2x2_200m.json`](paper/factorial_2x2_200m.json), [`paper/swla_niah.json`](paper/swla_niah.json)):** On a verified `0%`-overlap pure single-document 16K pool (`19` Python + `20` English documents, `0` `<|endoftext|>` boundaries), `AnchorKDA` beats `Kimi-KDA` across **all 4 scale × domain cells** under common fixed Log-N (`-0.0170` to `-0.0594 bpb`) and beats `RoPE+YaRN Transformer++` at `68M`. Training-free SWLA+Log-N (Liu et al., 2026) rescues NoPE-trained `Kimi-KDA` 16K NIAH from `0.0%` to `5.6%` (68M) and `14.4%` (164M, exceeding 1K), while our **3-seed clean 200M `2×2` factorial** (`12` checkpoints: `B01–B06, B13–B18`, seeds `42, 137, 2026`) confirms `v_0` drives **`94.3%`** of the 1K gain (`3/3` seeds) and cuts 16K single-document loss by **`-0.0356 bpb` Code / `-0.0159 bpb` Eng** under common fixed Log-N (`3/3` seeds), matching native trained `v_0+Log-N` (`0.6781/1.5060` vs `0.6801/1.5046`) without 1K calibration drift.
- **Three-Scale Study (`20M → 68M → 164M`) & Cross-Hybrid Transfer (`AnchorGDN`):** Lowers held-out approximate `bpb` on **28/28** Muon, **7/7** Plain-AdamW, and **7/7** same-pod `AnchorGDN` paired comparisons (**42/42** total; `AnchorGDN` cuts `16K` Code `bpb` by **`-0.1215`**, `0.8194 → 0.6979`).
- **Three-seed matched-init 200M gradient, gate-sign, RWKV-7 convex & representation audit ([`paper/option_b_results.json`](paper/option_b_results.json), [`paper/convex_200m.json`](paper/convex_200m.json), [`paper/v0_mechanism_200m.json`](paper/v0_mechanism_200m.json), [`paper/RESULTS_200M.md`](paper/RESULTS_200M.md)):** Across three independent `68M` seeds (`42, 137, 2026`, `200M` tokens, 6 arms = 18 checkpoints, zero RNG shift), signed `v_0` cuts average `1K` Python/English loss by **`1.53%`** (`1.01156 → 0.99609 bpb`; `1.55%` on zero-overlap windows), static captures **`61.8%`** (`1.00200`), **RWKV-7 convex `[0,1]` lerp (`C01–C03`)** captures **`68.6%`** (`1.00095`), `half_tanh` captures **`74.4%`** (`1.00005`; ReLU also trails at 40M), and `stopgrad` wipes out the gain (`1.01281`, `3/3` seeds). Signed `tanh` beats RWKV-7 convex on `3/3` seeds and `6/6` seed×domain pairs (`-0.00486 bpb` mean). Across all 18 checkpoints, Layer-0 Roy–Vetterli effective rank tracks loss linearly (**`r = -0.964`**; `+30.3%`, `25.71 → 33.49`), while signed `tanh` cuts token anisotropy by **`-33.2%`** (`0.3958 → 0.2642`; RWKV-7 convex leaves anisotropy unchanged at `0.3983` and learns positive `corr(g_t, cos) = +0.068` vs `-0.155` for signed `tanh`).
- **Inference-only decode optimization on NVIDIA RTX 4090 & Apple M1 ([`fast_decode.py`](fast_decode.py), [`paper/decode_bench_cuda.json`](paper/decode_bench_cuda.json)):** On frozen `68M` / `164M` checkpoints (RTX 4090 CUDA `bf16`, FP32 max logit diff `≤ 2.77e-5`, `8/8` argmax match), symmetric projection fusion + host-side Log-N (`fused_0byte`, **0 extra cache bytes**) eliminates `AnchorKDA`'s eager overhead (`164M B=1 16K`: `138.0 → 171.4 tok/s`, `+24.2%`). Exact scalar-factored QK-Norm MLA absorption (`fused_absorbed`, `+3.0%` logical state) cuts real batched (`B=16`) `16K` peak CUDA VRAM by **`25.5%`** (`3,865.8 → 2,881.7 MiB`) and sustains flat `16K` throughput of **`2,830.4 tok/s`** at `164M` (**`5.14×`** faster than eager `550.3 tok/s`, within `0.3%` of `Kimi-KDA`'s `2,839.2 tok/s`) and **`3,263.2 tok/s`** at `68M` (**`2.93×`** faster than eager). Cross-hardware Apple M1 MPS FP16 checks ([`paper/decode_bench.json`](paper/decode_bench.json)) confirm the same `4.2×–5.8×` `16K` speedup.

### Summary Table (Individual Runs; Corpus-Average Approx. `bpb`, Zero-Shot LAMBADA Word PPL & HellaSwag)

| Study / Opt | Model (Seed) | Code `1K` (`t`) | Code `8K` (`t`) | Code `16K` (`t`) | Eng `8K` (`t`) | LAMBADA (`500`) | HellaSwag | State@16K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`20M` Muon** (`300M` tok) | `Kimi-KDA` (`s42`) | `0.7736` | `0.7124` | `0.8621` | `1.2978` | `7.4%` (`8,122`) | `34.8%` | `16.2 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.7653`** (`-8.7`) | **`0.6424`** (`-16.1`) | **`0.7203`** (`-14.3`) | **`1.2485`** (`-19.2`) | **`9.8%`** (`5,367`) | **`35.0%`** | `16.2 MiB` |
| **`68M` AdamW** (`80M` tok) | `Kimi-KDA` (`s42`) | `0.8574` | `0.7460` | `0.8627` | `1.3432` | `4.0%` (`15,944`) | **`31.6%`** | `48.6 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.8330`** (`-21.5`) | **`0.7088`** (`-14.6`) | **`0.7970`** (`-11.6`) | **`1.3137`** (`-26.8`) | **`8.2%`** (`6,908`) | `31.0%` | `48.6 MiB` |
| **`68M` Muon** (`1.0B` tok) | `Transformer++ NoPE` (`s42`) | `0.6597` | `3.1025` | `3.6201` | `2.4177` | `11.8%` (`2,285`) | `35.2%` | `576.0 MiB` |
| | `Transformer++ RoPE+YaRN` (`s42*`) | `0.6352` | `0.5815` | `0.6734` | `1.1458` | `15.5%†` (`1,444`) | `34.8%†` | `576.0 MiB` |
| | `Qwen-GDN` (`s42`) | `0.6329` | `0.6628` | `0.8194` | `1.1859` | `12.2%` (`1,500`) | `35.6%` | `144.6 MiB` |
| | **`AnchorGDN` (`s42*`)** | `0.6267` | **`0.5861`** | **`0.6979`** | **`1.1464`** | `12.4%` (`1,383`) | `35.2%` | `144.6 MiB` |
| | `Kimi-KDA` (`s42`, ref) | `0.6242` | `0.5522` | `0.6614` | `1.1262` | `13.6%` (`1,322`) | `35.6%` | `48.6 MiB` |
| | `Kimi-KDA` (`s137`) | `0.6250` | `0.5506` | `0.6563` | `1.1245` | `14.4%` (`1,492`) | `35.0%` | `48.6 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.6164`** (`-9.2`) | **`0.5090`** (`-13.2`) | **`0.5730`** (`-11.0`) | **`1.0971`** (`-22.2`) | **`16.4%`** (`628`) | `34.0%` | **`48.6 MiB`** |
| | **`AnchorKDA` (`s137`)** | `0.6167` (`-5.0`) | `0.5136` (`-11.7`) | `0.5872` (`-9.7`) | `1.1027` (`-16.4`) | `15.6%` (`810`) | **`35.8%`** | **`48.6 MiB`** |
| **`164M` Muon** (`1.5B` tok) | `Kimi-KDA` (`s42`) | `0.5465` | `0.4809` | `0.5729` | `1.0571` | `16.6%` (`548`) | **`37.6%`** | `97.3 MiB` |
| | **`AnchorKDA` (`s42`)** | **`0.5394`** (`-9.1`) | **`0.4587`** (`-9.4`) | **`0.5304`** (`-8.7`) | **`1.0349`** (`-20.4`) | **`21.0%`** (`295`) | `36.2%` | **`97.3 MiB`** |

*(`*` `AnchorGDN s42` ran on a separate RTX 4090 host; `Transformer++ RoPE+YaRN s42` trained on an L4 in [`paper/rope_tf_1b.json`](paper/rope_tf_1b.json) with `†` full 5,153-item LAMBADA and 2,000-item standard-prompt HellaSwag; native RoPE without YaRN scores `1.5829` Code 16K / `1.3122` Eng 8K. Full scope boundaries and negative results are detailed in [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf) and [`paper/README.md`](paper/README.md).)*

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

- **Paper, Figures & Audited JSONs:** [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf), [`paper/anchor_kda.tex`](paper/anchor_kda.tex), [`paper/README.md`](paper/README.md), [`paper/KDA_EVIDENCE.md`](paper/KDA_EVIDENCE.md), [`paper/RESULTS_200M.md`](paper/RESULTS_200M.md), [`paper/figures/`](paper/figures/), [`paper/make_figures.py`](paper/make_figures.py), [`paper/verify_tables.py`](paper/verify_tables.py), [`paper/tier_a_results.json`](paper/tier_a_results.json), [`paper/option_b_results.json`](paper/option_b_results.json), [`paper/convex_200m.json`](paper/convex_200m.json), [`paper/rope_tf_1b.json`](paper/rope_tf_1b.json), [`paper/factorial_2x2_200m.json`](paper/factorial_2x2_200m.json), [`paper/v0_mechanism_200m.json`](paper/v0_mechanism_200m.json), [`paper/clean_single_doc_68m_164m.json`](paper/clean_single_doc_68m_164m.json), [`paper/zeroshot_eval.json`](paper/zeroshot_eval.json), [`paper/swla_niah.json`](paper/swla_niah.json), [`paper/overlap_audit.json`](paper/overlap_audit.json)
- **Archived Companion Small-Model Probes:** [`paper/archive_probes/`](paper/archive_probes/) (exploratory small-model feedback, routing, steering, repair, and replay companion studies; verified by [`paper/verify_feedback.py`](paper/verify_feedback.py))
- **Clean Paper Factories & Fast Decode:** [`anchor_kda.py`](anchor_kda.py) (`AnchorKDA`, `AnchorGDN`, `create_anchor_kda`, `create_anchor_gdn`), [`fast_decode.py`](fast_decode.py) (`FastKDADecoder`), [`paper/decode_bench.py`](paper/decode_bench.py), [`paper/decode_bench_cuda.json`](paper/decode_bench_cuda.json), [`paper/decode_bench.json`](paper/decode_bench.json)
- **Core Implementations:** [`rung15/nexus7_kda.py`](rung15/nexus7_kda.py), [`rung15/sota_2026_models.py`](rung15/sota_2026_models.py) (`KimiKDAHybrid`), [`rung2_gpu/peer_models.py`](rung2_gpu/peer_models.py) (`QwenGDNHybrid`, `AnchorGDNHybrid`, `TransformerPP`)
- **Evaluator & GPU Suites:** [`rung2_gpu/gold_eval.py`](rung2_gpu/gold_eval.py), [`rung2_gpu/run_stage2_ablation.py`](rung2_gpu/run_stage2_ablation.py), [`rung2_gpu/run_stage3_chinchilla.py`](rung2_gpu/run_stage3_chinchilla.py), [`rung2_gpu/run_stage4_scaling.py`](rung2_gpu/run_stage4_scaling.py), [`rung2_gpu/run_stage5_qwen_anchor.py`](rung2_gpu/run_stage5_qwen_anchor.py)
- **Raw Aggregate Logs:** [`rung2_gpu/stage2_ablation_results.json`](rung2_gpu/stage2_ablation_results.json), [`rung2_gpu/stage2_nohh_results.json`](rung2_gpu/stage2_nohh_results.json), [`rung2_gpu/stage3_chinchilla_results.json`](rung2_gpu/stage3_chinchilla_results.json), [`rung2_gpu/stage4_scaling_results.json`](rung2_gpu/stage4_scaling_results.json), [`rung2_gpu/stage5_qwen_anchor_results.json`](rung2_gpu/stage5_qwen_anchor_results.json)

```bash
# Run causality, step/seq parity, 68M bf16 stability, and dry-run tests (CPU, ~3 min)
pytest -v tests/

# Regenerate all 6 figures (300 DPI PNG + SVG) and verify tables, overlap audit, and feedback logs
python3 paper/make_figures.py
python3 paper/audit_tier_a.py
python3 -m paper.overlap_audit --verify
python3 -m paper.v0_mechanism_200m --verify
python3 -m paper.factorial_2x2_200m --verify
python3 -m paper.convex_200m --verify
python3 -m paper.rope_tf_1b --verify
python3 paper/verify_tables.py
python3 paper/verify_feedback.py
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
