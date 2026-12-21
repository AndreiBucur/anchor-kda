#!/usr/bin/env bash
# Check the committed evidence offline. No model weights or training data needed.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE
python3 paper/verify_tables.py "$@"
python3 paper/trajectory.py --verify
python3 paper/audit_tier_a.py
for study in overlap_audit v0_mechanism_200m factorial_2x2_200m convex_200m rope_tf_1b level1_eval; do
    python3 -m "paper.$study" --verify
done
python3 paper/paired_controls.py --verify
python3 paper/verify_feedback.py
python3 -m paper.kda_evidence
