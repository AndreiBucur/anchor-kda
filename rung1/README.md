# Archived Rung 1 Local Stress Tests & Normalization Helpers (`rung1/`)

[Main paper (PDF)](../paper/anchor_kda.pdf) · [Repository overview](../README.md) · [Research history](../lab/README.md)

This directory preserves the 8 December 2026 local Apple M1 stress-test stage (jittered-frame anti-overfit checks, 4K-BPE real-Python convergence, and early chunkwise linear-attention prototypes; see the historical [Rung 1 report](REPORT.md)).

The `rung1` package path is kept intact because active Paper 1 code and hash-pinned audit scripts import a shared normalization helper from it:

## Active Runtime Dependencies

| File | Role |
|---|---|
| [`baselines_2026/gated_deltanet.py`](baselines_2026/gated_deltanet.py) | Provides FP32-accumulated `RMSNorm`, `rms_norm`, and `inverse_rms` imported by [`fast_decode.py`](../fast_decode.py), [`rung15/`](../rung15/README.md), [`rung2_gpu/peer_models.py`](../rung2_gpu/peer_models.py), and [`output/audit-6533737/numerics.py`](../output/audit-6533737/numerics.py). |
| [`baselines_2026/transformer_nope_lora.py`](baselines_2026/transformer_nope_lora.py), [`bpe_tokenizer.py`](bpe_tokenizer.py), [`nexus_chunkwise.py`](nexus_chunkwise.py) | Early local helpers still referenced by legacy CLI options in `rung2_gpu/train_cuda.py`, `rung2_gpu/prepare_data.py`, and `rung15/models.py`. |

## Historical Rung-1 Scripts & Logs

`REPORT.md`, `test1_jitter.py`, `test3_real_python.py`, `test4_capacity_wall.py`, `test5_chunkwise_scaling.py`, `test6_mps_convergence.py`, and their `*_results.json` logs are preserved for provenance only and are superseded by the GPU AnchorKDA study in [`paper/anchor_kda.pdf`](../paper/anchor_kda.pdf).
