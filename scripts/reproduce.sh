#!/usr/bin/env bash
# Offline replication of the reported summaries and the mechanism demo.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/verify_paper.sh "$@"
python3 -m anchor_kda.minimal
python3 scripts/review.py test
