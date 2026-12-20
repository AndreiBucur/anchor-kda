# Archived Companion Small-Model Probe Studies

This directory archives the exploratory small-model companion studies (`route_*`, `reuse_*`, `steady_*`, `local_*`, `current_*`, `codebook*`, `choice_*`, `steer_*`, `repair*`, `replay*`, `decay_*`, `timing_*`, `transfer_*`, `depth_*`, `tap*`, `clip_*`, `REPLICA_DESIGN.md`, and `reviewer_package.py`) alongside their raw per-window JSON logs and design/results notes.

- **Core AnchorKDA / AnchorGDN paper & audited logs:** see [`../anchor_kda.pdf`](../anchor_kda.pdf) and [`../README.md`](../README.md).
- **Standalone stdlib verifier (still run in CI):**
  ```bash
  python3 paper/verify_feedback.py
  ```
- **Offline review bundle builder (companion draft):**
  ```bash
  python3 -m paper.archive_probes.reviewer_package
  ```
