# Research History & Lab Records (`lab/`)

[Main paper (PDF)](../paper/anchor_kda.pdf) · [Evidence review](../paper/KDA_EVIDENCE.md) · [Paper reproduction guide](../paper/README.md) · [Repository overview](../README.md) · [Research timeline](TIMELINE.md)

This directory preserves the chronological lab log, run ledger, and working notes that preceded and accompanied the **AnchorKDA / AnchorGDN** paper. For current audited claims, scope limits, and offline verification, start with the [main paper](../paper/anchor_kda.pdf), [evidence review](../paper/KDA_EVIDENCE.md), and [paper index](../paper/README.md). Older lab records below are preserved intact as historical provenance rather than rewritten after later corrections.

## How the experiments evolved

| Stage | Location | Dates | What was tested & why it changed |
|---|---|---|---|
| **Rung 0 — Local synthetic gauntlet** | `bench/`, `baselines/`, [`islands/`](../islands/README.md), [`program.md`](../program.md) | 7–8 Dec 2026 | Locked Transformer and JEPA baselines against four exploratory paradigm islands and Generation-2 `NEXUS-2.2` under fixed local CPU time budgets. Fast screening, but not evidence for general language modeling. |
| **Rung 1 & 1.5 — Stress tests & real Python** | [`rung1/`](../rung1/README.md), [`rung15/`](../rung15/README.md) | 8–9 Dec 2026 | Irregular-spacing (jitter) checks broke fixed-tap Rung-0 models and motivated chunkwise linear-attention hybrids (`3:1` recurrent + sparse attention), real 4K-BPE Python training, `Muon+AdamW`, and comparisons against Kimi-KDA and Qwen-GDN. |
| **Rung 2 — GPU language modeling & matched controls** | [`rung2_gpu/`](../rung2_gpu/README.md), [`paper/`](../paper/README.md), [`output/`](../output/README.md) | 9–20 Dec 2026 | Multi-scale bundled runs (`20M–164M`), the primary 3-seed matched-initialization `68M` `200M`-token direct-gradient study, exact train/validation overlap audits, validation-only `16K` controls, and fused/absorbed decode benchmarks. |
| **Archived companion probes** | [`paper/archive_probes/`](../paper/archive_probes/README.md), `output/pdf/` | 13 Dec 2026 | Small-model follow-ups on cross-architecture transfer, timing, forgetting granularity, reliance, fixed codebooks, steering, frozen-model repair, and replay. Preserved separately from the main AnchorKDA paper and audited offline via [`paper/verify_feedback.py`](../paper/verify_feedback.py). |

## Files in `lab/`

| File | Role |
|---|---|
| [`TIMELINE.md`](TIMELINE.md) | Dated chronological log of studies, negative results, audits, and decisions. Start here when reading lab history. |
| [`ledger.jsonl`](ledger.jsonl) | Append-only historical run log (`1,025` entries: `17` Rung-0 gauntlet runs and `1,008` Rung-2, probe, and audit records). Measurements and original logged paths are preserved verbatim. |
| [`runner.py`](runner.py) | Rung-0 evaluation runner and `pareto.md` generator. Resolves relocated historical `paper/*` probe paths to `paper/archive_probes/*` on read so regenerating `pareto.md` keeps working links without modifying `ledger.jsonl`. |
| [`pareto.md`](pareto.md) | Auto-generated Rung-0 synthetic leaderboard and index of logged Rung-2 checkpoint studies. |
| [`knowledge.md`](knowledge.md) | Detailed technical notes accumulated across Rung 0 through Rung 2; read alongside dated corrections in [`TIMELINE.md`](TIMELINE.md). |
| [`PROGRESS.md`](PROGRESS.md), [`hypotheses.json`](hypotheses.json) | Early December 2026 snapshots retained for provenance; superseded by [`TIMELINE.md`](TIMELINE.md) and [`paper/KDA_EVIDENCE.md`](../paper/KDA_EVIDENCE.md). |

## Reading historical numbers

Evaluation suites, context lengths, token budgets, and model recipes changed across stages. Only compare numbers from matched controls (see [`paper/KDA_EVIDENCE.md`](../paper/KDA_EVIDENCE.md) and [`TIMELINE.md`](TIMELINE.md) for current interpretations and superseded early claims).
