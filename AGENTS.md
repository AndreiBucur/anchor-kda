# AnchorKDA Research Repository — Agent Entry Point

Read this file first at the start of every session.

## Scope
This repository holds the **AnchorKDA / AnchorGDN** paper, audited results, and inference engine (`anchor_kda.py`, `fast_decode.py`, `paper/anchor_kda.pdf`), alongside the earlier Rung-0/Rung-1 local synthetic benchmark harness (`bench/`, `baselines/`, `islands/`, `rung1/`, `rung15/`) that led to the hybrid linear-attention study.

Primary research focus:
1. **Training & Inference Efficiency** (sub-linear state growth via 3:1 linear-attention hybrids, exact fused/absorbed decode)
2. **Long-Context Language Modeling & Extrapolation** (matched-target evaluation, fixed vs. learned attention temperature)
3. **Mechanistic & Gradient Controls** (matched-initialization ablations, direct backward gradient direction vs. norm)
4. **Honest Reporting** (documenting negative results, variance, and exact SHA-256 provenance)

## Hard Rules (Anti-Cheat & Scientific Rigor)
- **`bench/` and `baselines/` are IMMUTABLE.** Never edit them to inflate scores. Only fix genuine harness bugs with an explicit commit note and re-run all baselines afterward.
- **No task-specific hardcoding or oracle cheating.** Models receive ONLY the standardized token/observation interface defined in `bench/protocol.py`. No inspecting environment internals, no lookup tables hardcoded to task IDs, no peeking at future steps or sealed holdout seeds.
- **Fixed budget discipline.** Every Rung-0 evaluation enforces strict wall-clock, parameter, and memory limits via `lab/runner.py`.
- **Log every run.** Every experiment goes into `lab/ledger.jsonl` and updates `lab/pareto.md`. Record *why* an idea worked or failed in `lab/knowledge.md`.

## Map of the Lab
- `README.md` & `paper/anchor_kda.pdf` — Main AnchorKDA/AnchorGDN paper, Quick Start, and audited results
- `anchor_kda.py` & `fast_decode.py` — Clean paper model factories and zero-retraining fused/absorbed decoder
- `rung2_gpu/` — GPU training, evaluation, and 200M matched-init suites
- `program.md` — Archived early Rung-0/Rung-1 synthetic benchmark charter
- `bench/protocol.py` — Universal `BaseArchitecture` contract all models implement
- `bench/run_eval.py` — Immutable Rung-0 4-pillar evaluator (`coding_exec`, `computer_sim`, `memory_stress`, `profiler`)
- `baselines/` — Locked Rung-0 references (`transformer_llm.py`, `jepa_world.py`)
- `islands/` — Archived Rung-0 paradigm sandboxes (`island_a_*` .. `island_d_*`, plus `gen2_*`)
- `lab/TIMELINE.md` & `lab/knowledge.md` — Persistent scientific memory across sessions (read before proposing new ideas!)

## Session Boot Command
```bash
bash scripts/init_check.sh
```

## Verify Paper Tables & Tests
```bash
pytest -v tests/
python3 paper/verify_tables.py
python3 paper/audit_tier_a.py
```
