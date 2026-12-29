"""Recompute the primary contrast and check Table 2 against the interval logs."""

import json
import math
from pathlib import Path

import numpy as np


def primary_contrast(trajectory):
    # Same 32 blocks of eight windows, weighting and random draws as filtered.py.
    data = trajectory["per_window_bpb"]

    def array(arm):
        return np.array(
            [[data[arm][s]["6103"][d] for d in ("code", "eng")] for s in ("42", "137", "2026")],
            dtype=np.float64,
        )

    diff = array("signed") - array("detached")
    rng = np.random.default_rng(20261217)
    draws = np.zeros(10000)
    for domain in range(2):
        counts = rng.multinomial(32, np.full(32, 1 / 32), size=draws.size)
        blocks = diff[:, domain].mean(axis=0).reshape(32, 8).mean(axis=1)
        draws += (counts @ blocks) / 64
    seeds = diff.mean(axis=(1, 2))
    return seeds, seeds.std(ddof=1), diff.mean(axis=(0, 2)), np.quantile(draws, [0.025, 0.975])


def verify_switches(logs, study):
    expected = {
        f"switch_{start}_{mode}_{tag}"
        for start in (1220, 5950)
        for mode in ("off", "on", "direction", "strength")
        for tag in (("B02", "B04") if mode == "off" else ("D01", "D02"))
    }
    if set(study["switches"]) != expected:
        raise ValueError("Incomplete switch study")
    for run in sorted(expected):
        _, step, _, tag = run.split("_")
        start = int(step)
        end = start + 153
        branch = logs[run]
        control = logs[f"control_{start}_{tag}"]
        for log in (branch, control):
            records = log["intervals"]
            steps = [r["step"] for r in records]
            expected_steps = (
                [1221, 1245, 1270, 1300, 1373]
                if start == 1220
                else ([5951, 5975, 6000, 6100, 6103] if log is branch else [6000, 6100, 6103])
            )
            if steps != expected_steps:
                raise ValueError(f"{run}: invalid recording intervals")
            if any(r["clip_fraction"] != 0 for r in records):
                raise ValueError(f"{run}: clipping detected")
        left, right = branch["intervals"], control["intervals"]
        if left[0]["step"] != start + 1:
            raise ValueError(f"{run}: missing first step")
        for key in ("batch_sha256", "shared_sha256", "lr_scale", "data_sha256"):
            if left[-1][key] != right[-1][key]:
                raise ValueError(f"{run}: mismatched {key}")
        if start == 1220 and (right[0]["step"] != start + 1 or left[0]["loss"] != right[0]["loss"]):
            raise ValueError(f"{run}: first forward loss mismatch")
        for domain in ("code", "eng"):
            b = control["packed"][domain]
            delta = branch["packed"][domain] - b
            if not math.isclose(
                b, study["main"][tag][str(end)][domain]["packed"], abs_tol=1e-10
            ) or not math.isclose(delta, study["switches"][run][domain]["packed"], abs_tol=1e-10):
                raise ValueError(f"{run}: mismatched {domain} scores")


if __name__ == "__main__":

    def load(name):
        return json.loads(Path(__file__).with_name(name + ".json").read_text())

    verify_switches(load("switch_logs"), load("continuation_results"))
    print(primary_contrast(load("trajectory")))
