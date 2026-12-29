"""Report local and historical shared-weight digests without training."""

import argparse
import json
from pathlib import Path

from .training import PRESETS, matched_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, choices=[42, 137, 2026])
    parser.add_argument("--require-archive", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / "paper/results/trajectory.json"
    archived = json.loads(file.read_text())["provenance"]["seed_signatures"][str(args.seed)][
        "shared_sha256"
    ]
    _, _, local = matched_model("signed", args.seed, dict(PRESETS["50m"], vocab_size=50304), False)
    print(
        json.dumps(
            {"seed": args.seed, "local": local, "archived": archived, "match": local == archived}
        )
    )
    if args.require_archive and local != archived:
        raise SystemExit("Shared initialization differs from the archived run")


if __name__ == "__main__":
    main()
