# Core Hybrid Modules & Archived M1 Prototypes (`rung15/`)

[Main paper (PDF)](../paper/anchor_kda.pdf) · [Model factories](../anchor_kda.py) · [Fused decoder](../fast_decode.py) · [Repository overview](../README.md)

This package holds the core PyTorch building blocks used by **AnchorKDA**, **Kimi-KDA**, and the matched 200M-token training suite, alongside archived early local M1 prototyping scripts in [`archive/`](archive/README.md). The `rung15` module path is preserved so hash-pinned verification and audit scripts ([`paper/tier_a_causal_suite.py`](../paper/tier_a_causal_suite.py), [`output/audit-6533737/`](../output/audit-6533737/README.md)) remain directly importable without modifying recorded hashes.

## Active Paper 1 Modules

| File | Role |
|---|---|
| [`nexus7_kda.py`](nexus7_kda.py) | `NEXUS7KDA`, `NEXUS7KDABlock`, and `LogNMLABlock` implementing signed, detached, static, nonnegative, and convex first-layer value reuse and optional Log-N MLA scaling. Wrapped by [`anchor_kda.py`](../anchor_kda.py). |
| [`sota_2026_models.py`](sota_2026_models.py) | Reference 3:1 `KimiKDAHybrid`, `KimiKDABlock`, `MLABlock`, `DeepSeekMLA`, and `fast_chunkwise_kda`. |
| [`fast_ops.py`](fast_ops.py) | Stabilized chunkwise DeltaNet fallback (triangular solve), `fast_causal_conv4`, and gated latch helpers. |
| [`models.py`](models.py) | Shared `_middle_hybrid_attn_indices` layer-placement helper (plus early NEXUS-4 reference blocks). |
| [`test_muon_ablation.py`](test_muon_ablation.py) | `MuonAdamW` hybrid optimizer and 5-step Newton-Schulz orthogonalization (`zeropower_via_newtonschulz5`) used in the GPU training suites. |

## Archived Local Prototypes

- [`archive/`](archive/README.md) — Historical 8–9 Dec 2026 Apple M1 prototyping scripts (`NEXUS-4/5/6` arenas, early gate checks, local speed benchmarks, and JSON logs) that preceded the GPU AnchorKDA study. Not imported by Paper 1 models, inference, or tests.
