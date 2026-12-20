"""Recompute equally weighted domain scores with the corrected eligibility masks."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main(root):
    folder = Path(__file__).parent
    audit = json.loads((folder / "report.json").read_text())
    streams = json.loads((folder / "sampled.json").read_text())
    labels = [
        "base",
        "detached",
        "static",
        "convex",
        "half_tanh",
        "signed",
        "logn",
        "signed_logn",
    ]
    ids = [
        "B01 B03 B05",
        "D01 D02 D03",
        "B07 B08 B09",
        "C01 C02 C03",
        "T01 T02 T03",
        "B02 B04 B06",
        "B13 B14 B15",
        "B16 B17 B18",
    ]
    seeds = ["42", "137", "2026"]
    scores = np.empty((len(labels), 3, 2, 256))
    for arm, tags in enumerate(ids):
        for i, tag in enumerate(tags.split()):
            (rel,) = [
                s for s in audit["sha256"] if s.endswith("/" + tag + "/dev6103.json")
            ]
            data = (root / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != audit["sha256"][rel]:
                raise ValueError(f"Bad digest for {rel}")
            raw = json.loads(data)["per_span_bpb"]
            scores[arm, i] = [raw[d]["packed"] for d in ["code", "eng"]]
    out = {}
    for mode in [
        "original",
        "archive_target",
        "archive_full",
        "sampled_target",
        "sampled_full",
    ]:
        mask = np.ones((3, 2, 256), dtype=bool)
        if mode != "original":
            for i, seed in enumerate(seeds):
                source = (
                    streams[seed] if mode.startswith("sampled") else audit["panels"]
                )
                for j, dom in enumerate(["code", "eng"]):
                    mask[i, j, source["hold_" + dom][mode.split("_")[1] + "_hits"]] = (
                        False
                    )
        # Same resampled blocks for all seeds and arms. The seeds are held fixed.
        rng = np.random.default_rng(20261217)
        draws = np.zeros((len(labels), 3, 10000))
        for domain in range(2):
            weights = rng.multinomial(32, np.full(32, 1 / 32), size=10000).T
            valid = mask[:, domain].reshape(3, 32, 8)
            counts = valid.sum(-1) @ weights
            totals = (scores[:, :, domain].reshape(len(labels), 3, 32, 8) * valid).sum(
                -1
            ) @ weights
            draws += 0.5 * totals / counts
        means = ((scores * mask).sum(-1) / mask.sum(-1)).mean(-1)
        if mode.startswith("archive"):
            for j, label in enumerate(labels):
                old = audit["sensitivity"][
                    "hold200_drop_" + mode.split("_")[1] + "_hits"
                ][label]
                np.testing.assert_allclose(
                    means[j], old["seeds_42_137_2026"], atol=1e-7
                )
        aggregate = means.mean(1)
        summary = out[mode] = {}
        for j, label in enumerate(labels):
            diff = draws[j] - draws[0]
            summary[label] = {
                "mean": float(aggregate[j]),
                "share_signed_pct": float(
                    100 * (aggregate[j] - aggregate[0]) / (aggregate[5] - aggregate[0])
                ),
                "delta_vs_base_by_seed": (means[j] - means[0]).tolist(),
                "delta_vs_base": float(aggregate[j] - aggregate[0]),
                "conditional_block_ci95": np.quantile(
                    diff.mean(0), [0.025, 0.975]
                ).tolist(),
                "per_seed_ci95": np.quantile(diff, [0.025, 0.975], axis=1).T.tolist(),
            }
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
