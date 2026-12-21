# Archived Companion Small-Model Probe Studies

> **Historical scope.** This directory archives exploratory small-model experiments and checkpoint probes recorded on **13 December 2026** alongside their companion drafts ([5-page note](../../output/pdf/feedback_and_value_reuse.pdf), [expanded draft](../../output/pdf/feedback_and_value_reuse_expanded.pdf)). These studies are **separate from the core AnchorKDA / AnchorGDN paper** ([`../anchor_kda.pdf`](../anchor_kda.pdf), [`../README.md`](../README.md), [`../KDA_EVIDENCE.md`](../KDA_EVIDENCE.md)); read them alongside [`../FEEDBACK_PRIOR_WORK.md`](../FEEDBACK_PRIOR_WORK.md) and the dated corrections in [`../../lab/TIMELINE.md`](../../lab/TIMELINE.md).
>
> All archived per-window `*.json` logs and pre-registered protocol notes (`*_DESIGN.md`, `*_CONTROL.md`, `*_CONFIRM.md`, `*_DISTANCE.md`, `*_TIME.md`, `*_PRACTICE.md`, `*_SPECIFICITY.md`, `*_REPEAT.md`, `*_CONTENT.md`, `CURRENT_CHECK.md`) are frozen historical measurements whose SHA-256 hashes are checked by [`../verify_feedback.py`](../verify_feedback.py). Do not edit them.

## Study Index

- **Early transfer, timing, and decay screens:** [`TRANSFER_RESULTS.md`](TRANSFER_RESULTS.md) · [`TIMING_RESULTS.md`](TIMING_RESULTS.md) · [`DECAY_RESULTS.md`](DECAY_RESULTS.md)
- **68M checkpoint routing, depth, taps, and choice probes:** [`ROUTE_RESULTS.md`](ROUTE_RESULTS.md) ([tables](ROUTE_TABLES.md)) · [`CHOICE_RESULTS.md`](CHOICE_RESULTS.md) ([tables](CHOICE_TABLES.md))
- **Small-model value reuse, current-only, and codebook controls:** [`REUSE_RESULTS.md`](REUSE_RESULTS.md) ([tables](REUSE_TABLES.md)) · [`CODEBOOK_RESULTS.md`](CODEBOOK_RESULTS.md)
- **Steering, frozen-model repair, training age, and replay:** [`STEER_RESULTS.md`](STEER_RESULTS.md) ([tables](STEER_TABLES.md)) · [`REPAIR_RESULTS.md`](REPAIR_RESULTS.md) ([tables](REPAIR_TABLES.md)) · [`REPAIR_AGE_RESULTS.md`](REPAIR_AGE_RESULTS.md) ([tables](REPAIR_AGE_TABLES.md)) · [`REPLAY_RESULTS.md`](REPLAY_RESULTS.md) ([tables](REPLAY_TABLES.md))
- **Unexecuted 68M third-pair protocol (on hold):** [`REPLICA_DESIGN.md`](REPLICA_DESIGN.md)

## Offline Verification & Archived Commands

Run all commands from the repository root:

- **Standalone stdlib verifier (no third-party packages, checkpoints, or GPU; run in CI):**
  ```bash
  python3 paper/verify_feedback.py
  ```
- **Build and self-verify the optional companion offline review bundle ([`reviewer_package.py`](reviewer_package.py)):**
  ```bash
  python3 -m paper.archive_probes.reviewer_package
  # or write to a temporary path without modifying output/:
  python3 -m paper.archive_probes.reviewer_package --out /tmp/feedback_review.zip
  ```
- **Archived probe/analysis scripts:** invoke as `python3 -m paper.archive_probes.<module>` from the repository root (retraining and raw-corpus rebuilds require the original local data/checkpoint caches, which are not shipped in this repository).
