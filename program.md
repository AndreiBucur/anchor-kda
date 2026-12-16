# Archived Rung-0/Rung-1 Benchmark Charter (`program.md`)

> **Historical Note:** This file preserves the original Dec 2026 local Rung-0/Rung-1 synthetic benchmark charter (`bench/`, `baselines/`, `islands/`). For the published AnchorKDA/AnchorGDN language-modeling study and GPU evaluations, see [README.md](README.md), [paper/anchor_kda.pdf](paper/anchor_kda.pdf), and [lab/TIMELINE.md](lab/TIMELINE.md).

## Objective
Evaluate alternative sequence-modeling architectures against locked Transformer and JEPA baselines under identical local compute, memory, and data budgets before scaling to GPU language modeling.

## Hardware & Scaling Ladder
- **Rung 0 (Local M1, 8 GB RAM — Discovery Velocity):**
  - Target device: Apple M1 CPU (AMX-accelerated PyTorch — empirically 30x faster than MPS for micro-scale kernels).
  - Hard training budget: **20s per pillar** (~60s total training per full gauntlet run).
  - Target parameter budget: **≤ 500K trainable params** (efficiency bonus for smaller active footprints).
  - Purpose: Rapid paradigm invention (~15–30 experiments/hour), isolating algorithmic advantages cleanly.
- **Rung 1 (Local M1 — Stress & Scaling Slopes):**
  - Longer horizons (up to 8,192+ steps), larger codebases/OS worlds, scaling curves across 50K → 500K → 3M params, and sealed holdout validation (`--sealed`).
- **Rung 2 (Cloud GPU Burst, ~$50 budget — Real-World Proof):**
  - Only unlocked once a Generation-2+ candidate decisively beats both Transformer & JEPA baselines across ALL 4 pillars AND sealed holdout at Rung 0 & Rung 1.

## Locked Pareto Objective (`overall_score` ∈ [0, 1])
Computed identically in `bench/run_eval.py`:
- **25% `coding_score`**: `0.45 * exec_state_indist + 0.25 * exec_state_ood_len + 0.30 * bug_patch_exec_pass`
- **25% `computer_use_score`**: `0.45 * os_solve_indist + 0.35 * os_solve_ood + 0.20 * os_step_efficiency`
- **25% `memory_score`**: `0.35 * recall_long_extrap + 0.35 * continual_hmean + 0.30 * test_time_adapt_ep5`
- **25% `efficiency_score`**:
  - `0.30 * sample_efficiency_ratio` (accuracy at 20% data budget)
  - `0.30 * horizon_scaling_score` (`1 / (1 + max(0, latency_ratio_long_vs_short - 1.0))` — rewards O(1) memory/time)
  - `0.20 * speed_score` (throughput at long horizon vs reference)
  - `0.20 * compactness_score` (rewards low param count + low long-horizon RAM growth)

## Promotion Rules
1. Any new architecture must pass `tests/test_anti_cheat.py` (causality check, no future leakage, deterministic seed repeatability, budget compliance).
2. Keep an island variant only if it improves its island's Pareto frontier OR contributes a verified new scientific principle to `lab/knowledge.md`.
3. Never rely on a single scalar alone — inspect all 4 axes + sealed holdout before declaring a winner.
