# AnchorKDA Research Repository — Agent Entry Point

Read this file first at the start of every session.

## Scope
This repository holds the **AnchorKDA / AnchorGDN** paper ([`paper/anchor_kda.pdf`](paper/anchor_kda.pdf)), audited results, model factories ([`anchor_kda.py`](anchor_kda.py)), and exact fused/absorbed decode engine ([`fast_decode.py`](fast_decode.py)), alongside the preserved early Rung-0/Rung-1 local benchmark harness (`bench/`, `baselines/`, `islands/`, `rung1/`, `rung15/archive/`) that led to the hybrid linear-attention study.

Primary research focus:
1. **Mechanistic & Gradient Controls** (matched-initialization 68M/200M-token ablations, direct backward gradient direction vs. norm)
2. **Training & Inference Efficiency** (sub-linear state growth via 3:1 linear-attention hybrids, exact fused/absorbed decode)
3. **Long-Context Language Modeling & Extrapolation** (matched-target validation-only evaluation, fixed vs. learned attention temperature)
4. **Honest Reporting** (documenting negative results, truncated LR caveats, variance, and exact SHA-256 provenance)

## Hard Rules (Anti-Cheat & Scientific Rigor)
- **`bench/` and `baselines/` are IMMUTABLE.** Never edit them to inflate scores. Only fix genuine harness bugs with an explicit commit note and re-run all baselines afterward.
- **Frozen audit records are IMMUTABLE.** Never edit files under `output/audit-6533737/` (verified by `SHA256SUMS`) or `paper/tier_a_causal_suite.py` (SHA-256 verified by `paper/audit_tier_a.py`).
- **No task-specific hardcoding or oracle cheating.** Models receive ONLY the standardized token/observation interface defined in `bench/protocol.py`. No inspecting environment internals, no lookup tables hardcoded to task IDs, no peeking at future steps or sealed holdout seeds.
- **Fixed budget discipline.** Every Rung-0 evaluation enforces strict wall-clock, parameter, and memory limits via `lab/runner.py`.
- **Log every run.** Every experiment goes into `lab/ledger.jsonl` and updates `lab/pareto.md`. Record *why* an idea worked or failed in `lab/knowledge.md`.

## Map of the Lab
- [`README.md`](README.md) & [`paper/anchor_kda.pdf`](paper/anchor_kda.pdf) — Main AnchorKDA paper, Quick Start, and repository layout
- [`anchor_kda.py`](anchor_kda.py) & [`fast_decode.py`](fast_decode.py) — Clean paper model factories and zero-retraining fused/absorbed decoder
- [`paper/README.md`](paper/README.md) & [`paper/KDA_EVIDENCE.md`](paper/KDA_EVIDENCE.md) — Evidence index, reproduction commands, and detailed caveats
- [`output/README.md`](output/README.md) — Current status index for frozen pre-revision audit (`audit-6533737/`) and post-fix replay (`revision-b028f95/`)
- [`rung2_gpu/README.md`](rung2_gpu/README.md) — GPU training, evaluation, and 200M matched-init suites
- [`rung15/README.md`](rung15/README.md) — Active core KDA/NEXUS7/Muon modules and [`rung15/archive/`](rung15/archive/README.md) M1 prototypes
- [`rung1/README.md`](rung1/README.md) — Archived M1 stress tests plus shared FP32-accumulated `RMSNorm` (`rung1/baselines_2026/gated_deltanet.py`)
- [`program.md`](program.md), `bench/`, `baselines/`, [`islands/README.md`](islands/README.md) — Archived Rung-0 synthetic benchmark charter, immutable harness/baselines, and early paradigm sandboxes
- [`lab/README.md`](lab/README.md), [`lab/TIMELINE.md`](lab/TIMELINE.md) & [`lab/knowledge.md`](lab/knowledge.md) — Persistent scientific memory across sessions

## Session Boot Command
```bash
bash scripts/init_check.sh
```

## Verify Paper Tables & Tests
```bash
bash scripts/verify_paper.sh
python3 -m pytest -v tests/
```
