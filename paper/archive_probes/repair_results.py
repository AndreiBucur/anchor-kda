"""Recalculate the frozen-teacher repair contrasts within paired starts."""

import json

import numpy as np

from paper.archive_probes.repair_probe import METHODS, PLAN, SITE, STEPS_REPAIR, config
from paper.archive_probes.reuse_probe import BATCH, CFG, HERE, STEPS, digest, draw, make
from paper.archive_probes.steer_probe import CUTS
from paper.archive_probes.steer_results import by_start

OTHER = {"early": "late", "late": "early"}


def audit(repeat):
    prefix, seeds, load, threads = config(repeat)
    pool, panel = load()
    rows = {}
    versions = set()
    for i in range(2):
        src = json.loads((HERE / f"{prefix}_{i}.json").read_text())
        assert src["worker"] == i and src["threads"] == threads
        assert src["plan"] == digest(PLAN.read_bytes())
        assert (src["cfg"], src["batch"], src["steps"], src["repair_steps"]) == (
            CFG,
            BATCH,
            STEPS,
            STEPS_REPAIR,
        )
        assert src["pool"] == digest(pool) and src["data"] == {
            k: digest(x) for k, x in panel.items()
        }
        assert set(src["runs"]) == set(map(str, seeds[i::2]))
        versions.add(src["torch"])
        ctrl = HERE / f"steer_{i}.json"
        old = json.loads(ctrl.read_text())
        assert src["control"] == (None if repeat else digest(ctrl.read_bytes()))
        for s, variants in src["runs"].items():
            seed = int(s)
            ref = variants["teacher"]
            assert set(variants) == {"teacher"} | {
                f"{site}_{m}" for site in SITE for m in METHODS
            }
            assert ref["init"] == make("signed", seed)[1]
            assert ref["batches"] == digest(draw(pool, seed).numpy())
            assert np.shape(ref["train"]) == (STEPS, 4)
            for name, r in variants.items():
                assert set(r["scores"]) == set(CUTS)
                assert np.isfinite(r["train"]).all()
                assert r["params"] == (
                    520604 if name == "teacher" or name.endswith("_gate") else 522908
                )
                if name != "teacher":
                    assert len(r["train"]) == STEPS_REPAIR
                    site = name.split("_")[0]
                    for mode in (site, "both"):
                        assert r["scores"][mode] == ref["scores"][mode]
                for score in r["scores"].values():
                    assert set(score) == {"loss", "kl", "flips", "accuracy"}
                    for k, vals in score.items():
                        x = np.asarray(vals)
                        assert (
                            x.shape == (512,)
                            and np.isfinite(x).all()
                            and (x >= -1e-12).all()
                        )
                        if k in ("accuracy", "flips"):
                            assert (x <= 1).all() and (x * 128 % 1 == 0).all()
                    delta = np.abs(
                        np.subtract(
                            score["accuracy"], ref["scores"]["intact"]["accuracy"]
                        )
                    )
                    assert (delta <= score["flips"]).all()
            assert max(ref["scores"]["intact"]["flips"]) == 0
            assert np.max(np.abs(ref["scores"]["intact"]["kl"])) < 1e-12
            if not repeat:
                older = old["runs"][s]["full"]
                assert all(
                    older[k] == ref[k] for k in ("init", "batches", "train", "params")
                )
                for c in CUTS:
                    assert all(
                        older["scores"][c][k] == ref["scores"][c][k]
                        for k in ("loss", "accuracy")
                    )
                for site in SITE:
                    variants[f"{site}_penalty"] = old["runs"][s]["favor_" + site]
            rows[seed] = variants
    assert (
        len(versions) == 1 and len({r["teacher"]["init"] for r in rows.values()}) == 8
    )
    return rows


def decision(v):
    ok = v["intact_cost"]["both"]["hi"] < 0.010
    matched = v["saving"]["both"]["lo"] > 0
    close = v["kl_saving"]["both"]["lo"] > 0
    joint = ok and matched and close
    return {
        "quality": ok,
        "strict": v["intact_cost"]["both"]["hi"] < 0.005,
        "better_loss": matched,
        "closer": close,
        "partial": joint,
        "replacement": joint and v["residual"]["both"]["hi"] < 0.001,
        "beats_labels": v["over_labels"]["both"]["lo"] > 0,
    }


def specific(damaged, restored):
    q = {
        "saving": by_start(damaged),
        "restored": by_start(restored),
        "extra": by_start(damaged - restored),
    }
    q["passes"] = (
        q["saving"]["both"]["lo"] > 0
        and q["extra"]["both"]["lo"] > 0
        and q["restored"]["both"]["lo"] > -0.010
    )
    return q


def summarize(repeat):
    _, seeds, _, _ = config(repeat)
    rows = audit(repeat)

    def get(name, mode, k="loss"):
        return (
            np.asarray([rows[s][name]["scores"][mode][k] for s in seeds])
            .reshape(8, 2, 256)
            .mean(2)
        )

    intact = get("teacher", "intact")
    out = {
        "seeds": list(seeds),
        "intact": by_start(intact),
        "both_cut": by_start(get("teacher", "both")),
    }
    start = 0 if repeat else 2
    out["specificity"] = {
        "seeds": list(seeds[start:]),
        "design": digest((HERE / "REPAIR_SPECIFICITY.md").read_bytes()),
    }
    for site, cut in OTHER.items():
        check = out["specificity"][site] = {}
        extra = {}
        ref = get("teacher", cut)
        out[site] = {
            "unrepaired": by_start(ref),
            "original_gap": by_start(ref - intact),
            "original_kl": by_start(get("teacher", cut, "kl")),
        }
        for m in METHODS:
            name = f"{site}_{m}"
            adapted = get(name, cut)
            z = {
                "matched_loss": adapted,
                "saving": ref - adapted,
                "residual": adapted - intact,
                "intact_cost": get(name, "intact") - intact,
                "restored_kl": get(name, "intact", "kl"),
                "kl": get(name, cut, "kl"),
                "kl_saving": get("teacher", cut, "kl") - get(name, cut, "kl"),
                "over_labels": get(f"{site}_labels", cut) - adapted,
                "over_gate": get(f"{site}_gate", cut) - adapted,
                "accuracy_gain": get(name, cut, "accuracy")
                - get("teacher", cut, "accuracy"),
                "agreement_gain": get("teacher", cut, "flips")
                - get(name, cut, "flips"),
                "restored_accuracy_gain": get(name, "intact", "accuracy")
                - get("teacher", "intact", "accuracy"),
            }
            if not repeat:
                z["over_penalty"] = get(f"{site}_penalty", cut) - adapted
            report = {k: by_start(v) for k, v in z.items()}
            report["decisions"] = decision(report)
            out[site][m] = report
            check[m] = specific(z["saving"][start:], -z["intact_cost"][start:])
            extra[m] = (z["saving"] + z["intact_cost"])[start:]
        check["teacher_minus_labels"] = by_start(extra["matrix"] - extra["labels"])
    return out


if __name__ == "__main__":
    import sys

    for repeat in [False] if "--first" in sys.argv else [False, True]:
        result = summarize(repeat)
        path = HERE / ("repair_new_summary.json" if repeat else "repair_summary.json")
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        for site in SITE:
            for m in METHODS:
                r = result[site][m]
                print(
                    path.stem,
                    site,
                    m,
                    r["decisions"],
                    *(
                        round(r[k]["both"]["avg"], 6)
                        for k in ("saving", "intact_cost", "kl_saving", "residual")
                    ),
                )
