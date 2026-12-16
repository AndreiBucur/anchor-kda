#!/usr/bin/env bash
set -euo pipefail

echo "=== NewArchitectureOfAI Lab Boot Check ==="
python3 -c "import torch, numpy, scipy; print(f'Python OK | torch {torch.__version__} | numpy {numpy.__version__}')"
git status -s
if [ -f lab/pareto.md ]; then
  echo ""
  echo "=== Current Pareto Frontier ==="
  cat lab/pareto.md
fi
if [ -f lab/ledger.jsonl ]; then
  echo ""
  echo "Logged runs: $(wc -l < lab/ledger.jsonl)"
  if [ -f lab/TIMELINE.md ]; then
    echo "Research timeline: lab/TIMELINE.md — check prior findings before scheduling experiments."
    python3 - <<'PY'
import json
import re
from pathlib import Path

timeline = Path("lab/TIMELINE.md").read_text()
marker = re.search(r"<!-- ledger-through: (\S+) -->", timeline)
tags = [json.loads(line)["tag"] for line in Path("lab/ledger.jsonl").read_text().splitlines() if line.strip()]
if not marker or marker[1] not in tags:
    print("Timeline checkpoint missing from the ledger. Verify coverage.")
else:
    remaining = tags[tags.index(marker[1])+1:]
    if remaining:
        print(f"Timeline review pending for {len(remaining)} ledger entries, starting with {remaining[0]}.")
PY
  fi
fi
echo "=== Boot Check Complete ==="
