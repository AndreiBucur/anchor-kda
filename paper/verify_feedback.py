"""Recompute headline results using only Python's standard library. Run without -O."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

_HERE = Path(__file__).resolve().parent
ROOT = _HERE / "archive_probes" if (_HERE / "archive_probes").is_dir() else _HERE


def read(name):
    return json.loads((ROOT / name).read_text())


def verify_integrity():
    index = ROOT / "SHA256SUMS"
    if index.exists():
        for row in index.read_text().splitlines():
            sha, name = row.split("  ", 1)
            assert Path(name).name == name
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name


def close(x, y):
    if not math.isclose(x, y, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{x} differs from reported {y}")


def score(row, mode, exclude=(), offset=0):
    v = row["scores"][mode]
    n = len(v["code"])
    assert len(v["eng"]) == n
    return mean(
        mean(z for j, z in enumerate(v[d]) if offset + n * i + j not in exclude)
        for i, d in enumerate(("code", "eng"))
    )


def paired_t(name, values, reported):
    assert len(values) in (6, 8)
    m = mean(values)
    # Two-sided 95% Student critical values using n-1 degrees of freedom.
    w = (
        {8: 2.3646242515927844, 6: 2.570581835636314}[len(values)]
        * stdev(values)
        / math.sqrt(len(values))
    )
    for k, value in (("avg", m), ("lo", m - w), ("hi", m + w)):
        close(value, reported[k])
    print(
        f"{name:38} {m:+.6f} [{m - w:+.6f}, {m + w:+.6f}]   {sum(v > 0 for v in values)}/{len(values)} positive"
    )


def small(study):
    result = {}
    for i in range(2):
        data = read(f"{study}_{i}.json")
        for seed, models in data["runs"].items():
            assert seed not in result
            assert len({r["init"] for r in models.values()}) == 1
            assert len({r["batches"] for r in models.values()}) == 1
            assert len({r["train"][0][0] for r in models.values()}) == 1
            assert all(len(r["train"]) == 240 for r in models.values())
            result[seed] = models
    assert len(result) == 8
    return result


def training():
    a, b, c = map(small, ("reuse", "steady", "local"))
    assert set(a) == set(c) and not set(a) & set(b)
    for s in a:
        assert all(
            row[k] == a[s]["signed"][k]
            for row in c[s].values()
            for k in ("batches", "init")
        )
    one = read("reuse_summary.json")["training"]
    two = read("steady_summary.json")
    three = read("local_summary.json")

    def gap(g, arm, ref, scale="1.0", other=None):
        return score(g[arm], scale) - score(g[ref], other or scale)

    paired_t(
        "Extra removal cost with feedback",
        [
            gap(g, "signed", "detached", "0.0") - gap(g, "signed", "detached")
            for g in a.values()
        ],
        one["excess"]["both"],
    )
    paired_t(
        "Feedback advantage over blocking",
        [gap(g, "detached", "signed") for g in a.values()],
        one["full_benefit"]["both"],
    )
    paired_t(
        "Random removal, ordinary cost",
        [gap(g, "missing", "signed") for g in a.values()],
        one["missing_intact_cost"]["both"],
    )
    paired_t(
        "Random removal, saving after cut",
        [gap(g, "signed", "missing", "0.0") for g in a.values()],
        one["missing_cut_benefit"]["both"],
    )
    for label, rows in [("First", a), ("Second", b)]:
        paired_t(
            label + " full vs original benefit",
            [gap(g, "base", "signed") for g in rows.values()],
            (one["full_over_base"] if rows is a else two["full_vs_base"])["both"],
        )
    paired_t(
        "Weaker shortcut, ordinary cost",
        [gap(g, "steady", "signed", "0.75", "1.0") for g in b.values()],
        two["ordinary_cost"]["both"],
    )
    paired_t(
        "Weaker shortcut, saving after cut",
        [gap(g, "signed", "steady", "0.0") for g in b.values()],
        two["cut_saving"]["both"],
    )
    for arm in ("current", "late", "current_late"):
        paired_t(
            arm + " vs full cost",
            [gap(a[s] | c[s], arm, "signed") for s in a],
            three[arm]["cost"]["both"],
        )
        paired_t(
            arm + " vs original benefit",
            [gap(a[s] | c[s], "base", arm) for s in a],
            three[arm]["benefit"]["both"],
        )

    d = small("current")
    assert set(b) == set(d)
    checked = read("current_summary.json")["current"]
    for s in b:
        assert all(d[s]["current"][k] == b[s]["signed"][k] for k in ("batches", "init"))
    paired_t(
        "Panel two current vs full cost",
        [gap(b[s] | d[s], "current", "signed") for s in b],
        checked["cost"]["both"],
    )
    paired_t(
        "Panel two current vs original benefit",
        [gap(b[s] | d[s], "base", "current") for s in b],
        checked["benefit"]["both"],
    )


def codebooks():
    first = read("codebook_summary.json")
    repeat = (
        ("frozen", "shared")
        if first["frozen"]["passes"]
        else (("blocked",) if first["blocked"]["passes"] else ())
    )
    for i, arms in enumerate([("frozen", "shared", "blocked"), repeat]):
        if not arms:
            continue
        base = small(("reuse", "steady")[i])
        live = small(("local", "current")[i])
        tested = small(f"codebook{i}")
        summary = first if not i else read("codebook_check.json")
        assert set(base) == set(live) == set(tested) == set(map(str, summary["seeds"]))
        rows = []
        for seed in map(str, summary["seeds"]):
            assert set(tested[seed]) == set(arms)
            group = dict(
                tested[seed], current=live[seed]["current"], base=base[seed]["base"]
            )
            for key in ("init", "batches"):
                assert len({r[key] for r in group.values()}) == 1
            assert len({r["train"][0][0] for r in group.values()}) == 1
            rows.append(group)

        def compare(label, left, right, reported, scale="1.0", rows=rows, i=i):
            vals = [score(g[left], scale) - score(g[right], "1.0") for g in rows]
            paired_t(f"Panel {i + 1} {label}", vals, reported["both"])
            for a, b in zip(vals, reported["both"]["seeds"], strict=True):
                close(a, b)

        for arm in arms:
            r = summary[arm]
            compare(arm + " vs original gain", "base", arm, r["benefit"])
            compare(arm + " vs current cost", arm, "current", r["cost"])
            compare(arm + " deletion", arm, arm, r["penalty"], "0.0")
            assert r["passes"] == (
                r["benefit"]["both"]["lo"] > 0 and r["cost"]["both"]["hi"] < 0.010
            )
        if "blocked" in arms:
            for name in ("current", "blocked"):
                curve = [
                    score(g[name], "0.0")
                    + score(g[name], "1.0")
                    - 2 * score(g[name], "0.5")
                    for g in rows
                ]
                paired_t(
                    f"Panel {i + 1} {name} curvature",
                    curve,
                    summary[name]["curvature"]["both"],
                )
            half_excess = [
                score(g["current"], "0.5")
                - score(g["current"], "1.0")
                - score(g["blocked"], "0.5")
                + score(g["blocked"], "1.0")
                for g in rows
            ]
            paired_t(
                f"Panel {i + 1} extra half cost",
                half_excess,
                summary["half_excess"]["both"],
            )
            cut_gap = [
                score(g["current"], "0.0") - score(g["blocked"], "0.0") for g in rows
            ]
            excess = [
                gap + score(g["blocked"], "1.0") - score(g["current"], "1.0")
                for gap, g in zip(cut_gap, rows, strict=True)
            ]
            paired_t(
                f"Panel {i + 1} removed loss gap", cut_gap, summary["cut_gap"]["both"]
            )
            paired_t(
                f"Panel {i + 1} extra removal cost", excess, summary["excess"]["both"]
            )
        for label, a, b in (
            ("identity", "shared", "frozen"),
            ("evolution", "frozen", "blocked"),
            ("feedback", "blocked", "current"),
        ):
            if a in rows[0] and b in rows[0]:
                compare(label, a, b, summary[label])


def checkpoints():
    manifest = read("route_manifest.json")
    omit = set(manifest["matches"])
    s = read("reuse_summary.json")
    for group, source, start in (("depth", "confirm", 96), ("taps", "screen", 0)):
        old = read(f"route_{source}.json")["runs"]
        edits = read(f"{group}_scores.json")["runs"]
        changes = {}
        for tag, new in edits.items():
            ref = old["200_" + tag]
            assert new["sha"] == ref["sha"]
            d = changes[tag] = {}
            intact = score(ref, "1.0", omit, start)
            for k in new["scores"]:
                d[k] = score(new, k, omit, start) - intact
            if group == "depth":
                d["all"] = score(ref, "0.0", omit, start) - intact
                d["depth_interaction"] = d["all"] - d["early"] - d["late"]
            else:
                d["gap"] = d["past"] - d["current"]
                d["short_gap"] = d["short_past"] - d["short_current"]
        for k in changes["B02"]:
            f = mean(changes[t][k] for t in ("B02", "B04"))
            b = mean(changes[t][k] for t in ("D01", "D02"))
            for key, x in (("full", f), ("blocked", b), ("excess", f - b)):
                close(x, s[group]["filtered"][k][key]["mean"]["avg"])
            print(f"{group:6} {k:22} full {f:+.6f}  blocked {b:+.6f}")


def choices():
    omitted = set(read("route_manifest.json")["matches"])
    groups = ("retained", "lost", "gained", "same_wrong", "changed_wrong")
    for suffix, panel, n, start, ages in (
        ("scores", "confirm", 96, 96, ("200",)),
        ("time", "screen", 48, 0, ("40", "200")),
    ):
        saved = read("choice_" + suffix + ".json")
        summary = read(
            "choice_summary.json" if suffix == "scores" else "choice_time_summary.json"
        )
        old = read("route_" + panel + ".json")
        assert (
            saved["reference"]
            == hashlib.sha256(
                (ROOT / ("route_" + panel + ".json")).read_bytes()
            ).hexdigest()
        )
        keep = [
            [i for i in range(d * n, d * n + n) if i + start not in omitted]
            for d in (0, 1)
        ]
        assert list(map(len, keep)) == summary["windows"]
        per_age = {}
        for age in ages:
            stats = {}
            for tag in ("B02", "B04", "D01", "D02"):
                key = age + "_" + tag
                run = saved["runs"][tag if suffix == "scores" else key]
                ref = old["runs"][key]
                assert run["sha"] == ref["sha"]
                v = run["scores"]
                assert all(len(val) == 2 * n for val in v.values())
                for k, s in (("intact", "1.0"), ("cut", "0.0"), ("half", "0.5")):
                    recorded = ref["scores"][s]
                    assert (
                        max(
                            abs(a - b)
                            for a, b in zip(
                                v[k], recorded["code"] + recorded["eng"], strict=True
                            )
                        )
                        < 1e-6
                    )
                for i in range(2 * n):
                    close(sum(v[g][i] for g in groups), 1)
                    close(v["lost"][i] - v["gained"][i], v["acc1"][i] - v["acc0"][i])
                    close(
                        v["flip"][i],
                        v["lost"][i] + v["gained"][i] + v["changed_wrong"][i],
                    )
                    close(
                        sum(v[g + "_loss"][i] for g in groups),
                        v["cut"][i] - v["intact"][i],
                    )
                q = {
                    k: mean(mean(values[i] for i in ids) for ids in keep)
                    for k, values in v.items()
                }
                q.update(
                    accuracy_cost=q["acc1"] - q["acc0"],
                    half_accuracy_cost=q["acc1"] - q["acch"],
                    loss_cost=q["cut"] - q["intact"],
                    half_cost=q["half"] - q["intact"],
                    convex=(q["cut"] + q["intact"]) / 2 - q["mid"],
                    path=q["mid"] - q["half"],
                    stable_loss=q["retained_loss"] + q["same_wrong_loss"],
                )
                q["flipped_loss"] = q["loss_cost"] - q["stable_loss"]
                q["bend"] = q["convex"] + q["path"]
                stats[tag] = q
            per_age[age] = stats
        if suffix == "time":
            per_age["growth"] = {
                t: {k: v - per_age["40"][t][k] for k, v in row.items()}
                for t, row in per_age["200"].items()
            }
        for age, stats in per_age.items():
            for k in stats["B02"]:
                for seed, full, blocked in (
                    ("42", "B02", "D01"),
                    ("137", "B04", "D02"),
                ):
                    f, b = stats[full][k], stats[blocked][k]
                    for name, value in (("full", f), ("blocked", b), ("excess", f - b)):
                        close(value, summary[age][name][k][seed]["avg"])
                for name in ("full", "blocked", "excess"):
                    row = summary[age][name][k]
                    close(
                        mean(row[s]["avg"] for s in ("42", "137")), row["mean"]["avg"]
                    )
            print(
                panel,
                age,
                "extra accuracy cost (pp)",
                round(100 * summary[age]["excess"]["accuracy_cost"]["mean"]["avg"], 5),
            )


def steer(repeat=False):
    """Rebuild steering criteria independently from per-window losses."""
    prefix = "steer_repeat" if repeat else "steer"
    scores = small(prefix)
    result = read(prefix + "_summary.json")
    assert set(scores) == set(map(str, result["seeds"]))
    plan = hashlib.sha256(
        (ROOT / ("STEER_REPEAT.md" if repeat else "STEER_DESIGN.md")).read_bytes()
    ).hexdigest()
    a, b = (read(f"{prefix}_{i}.json") for i in (0, 1))
    assert a["plan"] == b["plan"] == plan
    assert all(a[k] == b[k] for k in ("torch", "cfg", "pool", "data", "steps", "batch"))
    if repeat:
        assert not set(scores) & set(small("steer"))
        assert a["data"] == read("steady_0.json")["data"]
    for name in () if repeat else ("code", "eng"):
        assert a["data"][name] == read("reuse_" + name + ".json")["sha256"]
    assert not (set(scores) & (set(small("reuse")) | set(small("steady"))))
    assert len({g["full"]["batches"] for g in scores.values()}) == 8
    assert len({g["full"]["init"] for g in scores.values()}) == 8
    values = []
    for seed in result["seeds"]:
        arms = scores[str(seed)]
        expected = {"full", "favor_early", "favor_late"}
        if not repeat:
            expected.update(("neither", "return_early", "return_late"))
        assert set(arms) == expected
        assert len({tuple(r["train"][0]) for r in arms.values()}) == 1
        row = {}
        for arm, r in arms.items():
            assert r["params"] == 520604
            v = {}
            for key, raw in r["scores"].items():
                assert (
                    len(raw["loss"]) == len(raw["accuracy"]) == len(raw["flips"]) == 512
                )
                v[key] = mean(raw["loss"])
                v[key + "_accuracy"] = mean(raw["accuracy"])
                if key != "intact":
                    v[key + "_flips"] = mean(raw["flips"])
            for index, site in enumerate(("early", "late")):
                v[site + "_gate"] = mean(
                    g[index] for g in r["scores"]["intact"]["gate"]
                )
            for site in ("early", "late", "both"):
                v[site + "_penalty"] = v[site] - v["intact"]
                v[site + "_accuracy_drop"] = (
                    v["intact_accuracy"] - v[site + "_accuracy"]
                )
            row[arm] = v
        values.append(row)
    for arm, measures in result["arms"].items():
        for key, data in measures.items():
            close(mean(x[arm][key] for x in values), data["both"]["avg"])
    split = 0 if repeat else 2
    control = result["restricted"]
    assert control["seeds"] == result["seeds"][split:]
    assert (
        control["design"]
        == hashlib.sha256(
            (ROOT / ("STEER_REPEAT.md" if repeat else "STEER_CONTROL.md")).read_bytes()
        ).hexdigest()
    )
    for site, other in (("early", "late"), ("late", "early")):
        saved = []
        general = []
        for row in values[split:]:
            trained = row["favor_" + site]
            saved.append(row["full"][other] - trained[other])
            general.append(row["full"]["both"] - trained["both"])
        for k, vs in (
            ("matched_saving", saved),
            ("general_saving", general),
            ("selective", [a - b for a, b in zip(saved, general, strict=True)]),
        ):
            paired_t(site + " " + k, vs, control[site][k]["both"])
        u = control[site]
        assert u["adaptation"] == (u["matched_saving"]["both"]["lo"] > 0)
        assert u["selective_adaptation"] == (
            u["adaptation"] and u["selective"]["both"]["lo"] > 0
        )
    for method in ("favor",) if repeat else ("return", "favor"):
        report = result[method]
        deltas = {}
        for row in values:
            ref = row["full"]
            for site, other in (("early", "late"), ("late", "early")):
                selected = row[method + "_" + site]
                against = row[method + "_" + other]
                j = site + "_penalty"
                k = other + "_penalty"
                diff = {
                    "shift": selected[j] - against[j],
                    "preference": selected[j] - selected[k],
                    "increase": selected[j] - ref[j],
                    "decrease": ref[j] - against[j],
                    "cost": selected["intact"] - ref["intact"],
                    "cut_saving": ref["both"] - selected["both"],
                    "penalty_reduction": ref["both_penalty"] - selected["both_penalty"],
                }
                for key, val in diff.items():
                    deltas.setdefault(site + "_" + key, []).append(val)
        for key, vs in deltas.items():
            paired_t(method + " " + key, vs, report[key]["both"])
            for left, right in zip(vs, report[key]["both"]["seeds"], strict=True):
                close(left, right)
        flags = report["decisions"]
        sites = ("early", "late")
        for test in ("preference", "shift"):
            assert flags[test] == all(
                report[s + "_" + test]["both"]["lo"] > 0 for s in sites
            )
        assert flags["transfer"] == all(
            report[s + "_" + k]["both"]["lo"] > 0
            for s in sites
            for k in ("increase", "decrease")
        )
        for test, margin in (("quality", 0.010), ("strict", 0.005)):
            assert flags[test] == all(
                report[s + "_cost"]["both"]["hi"] < margin for s in sites
            )
        assert flags["joint"] == (flags["quality"] and flags["shift"])
        assert flags["joint_transfer"] == (flags["joint"] and flags["transfer"])
        assert flags["joint_reversal"] == (flags["joint"] and flags["preference"])
        for s in sites:
            assert flags[s + "_robust"] == (
                report[s + "_cost"]["both"]["hi"] < 0.010
                and all(
                    report[s + "_" + k]["both"]["lo"] > 0
                    for k in ("cut_saving", "penalty_reduction")
                )
            )


def repair(repeat):
    prefix = "repair_new" if repeat else "repair"
    summary = read(prefix + "_summary.json")
    seeds = summary["seeds"]
    assert len(set(seeds)) == len(seeds) == 8
    plan = hashlib.sha256((ROOT / "REPAIR_DESIGN.md").read_bytes()).hexdigest()
    rows = {}
    previous = small("steer")
    if repeat:
        assert not set(map(str, seeds)) & (set(previous) | set(small("steer_repeat")))
    for i in range(2):
        data = read(f"{prefix}_{i}.json")
        ref = read(f"steer{'_repeat' if repeat else ''}_{i}.json")
        assert data["plan"] == plan and data["repair_steps"] == 64
        assert data["data"] == ref["data"] and data["pool"] == ref["pool"]
        assert set(data["runs"]) == set(map(str, seeds[i::2]))
        if not repeat:
            assert (
                data["control"]
                == hashlib.sha256((ROOT / f"steer_{i}.json").read_bytes()).hexdigest()
            )
        rows.update(data["runs"])
    assert len({g["teacher"]["init"] for g in rows.values()}) == 8
    assert len({g["teacher"]["batches"] for g in rows.values()}) == 8
    for s, g in rows.items():
        t = g["teacher"]
        assert len(t["train"]) == 240 and t["params"] == 520604
        if not repeat:
            old = previous[s]["full"]
            assert all(t[k] == old[k] for k in ("init", "batches", "train"))
            for k, raw in t["scores"].items():
                assert all(raw[x] == old["scores"][k][x] for x in ("loss", "accuracy"))
        for site in ("early", "late"):
            for method in ("matrix", "gate", "labels"):
                r = g[site + "_" + method]
                assert len(r["train"]) == 64
                assert r["params"] == (520604 if method == "gate" else 522908)
                for cut in (site, "both"):
                    assert r["scores"][cut] == t["scores"][cut]
    means = {}
    for s, g in rows.items():
        for arm, r in g.items():
            for mode, raw in r["scores"].items():
                for k, values in raw.items():
                    assert len(values) == 512
                    means[s, arm, mode, k] = mean(values)
    for site, cut in (("early", "late"), ("late", "early")):
        extra = {}
        sub = summary["specificity"]
        assert sub["seeds"] == seeds[(0 if repeat else 2) :]
        assert (
            sub["design"]
            == hashlib.sha256((ROOT / "REPAIR_SPECIFICITY.md").read_bytes()).hexdigest()
        )
        for method in ("gate", "matrix", "labels"):
            arm = site + "_" + method
            report = summary[site][method]
            diffs = {
                "saving": ("teacher", cut, arm, cut, "loss"),
                "residual": (arm, cut, "teacher", "intact", "loss"),
                "intact_cost": (arm, "intact", "teacher", "intact", "loss"),
                "over_labels": (site + "_labels", cut, arm, cut, "loss"),
                "kl_saving": ("teacher", cut, arm, cut, "kl"),
                "accuracy_gain": (arm, cut, "teacher", cut, "accuracy"),
                "agreement_gain": ("teacher", cut, arm, cut, "flips"),
            }
            for label, (left, a, right, b, k) in diffs.items():
                vals = [
                    means[str(s), left, a, k] - means[str(s), right, b, k]
                    for s in seeds
                ]
                paired_t(f"{prefix} {arm} {label}", vals, report[label]["both"])
                for x, y in zip(vals, report[label]["both"]["seeds"], strict=True):
                    close(x, y)
            if not repeat:
                vs = [
                    mean(previous[str(s)]["favor_" + site]["scores"][cut]["loss"])
                    - means[str(s), arm, cut, "loss"]
                    for s in seeds
                ]
                paired_t(arm + " vs penalty", vs, report["over_penalty"]["both"])
            d = report["decisions"]
            assert d["quality"] == (report["intact_cost"]["both"]["hi"] < 0.010)
            assert d["strict"] == (report["intact_cost"]["both"]["hi"] < 0.005)
            assert d["closer"] == (report["kl_saving"]["both"]["lo"] > 0)
            assert d["better_loss"] == (report["saving"]["both"]["lo"] > 0)
            assert d["partial"] == (d["quality"] and d["closer"] and d["better_loss"])
            assert d["replacement"] == (
                d["partial"] and report["residual"]["both"]["hi"] < 0.001
            )
            assert d["beats_labels"] == (report["over_labels"]["both"]["lo"] > 0)
            q = sub[site][method]
            partial = {}
            for mode, key in ((cut, "saving"), ("intact", "restored")):
                partial[key] = [
                    means[str(s), "teacher", mode, "loss"]
                    - means[str(s), arm, mode, "loss"]
                    for s in sub["seeds"]
                ]
                paired_t(arm + " " + key, partial[key], q[key]["both"])
            extra[method] = [
                a - b
                for a, b in zip(partial["saving"], partial["restored"], strict=True)
            ]
            paired_t(arm + " extra", extra[method], q["extra"]["both"])
            assert q["passes"] == (
                q["extra"]["both"]["lo"] > 0
                and q["saving"]["both"]["lo"] > 0
                and q["restored"]["both"]["lo"] > -0.010
            )
        paired_t(
            site + " teacher vs label specificity",
            [a - b for a, b in zip(extra["matrix"], extra["labels"], strict=True)],
            sub[site]["teacher_minus_labels"]["both"],
        )


def practice(repeat):
    prefix = "repair_new" if repeat else "repair"
    estimate = read(prefix + "_practice.json")
    assert estimate["seeds"] == read(prefix + "_summary.json")["seeds"]
    raw, ctrl = {}, {}
    for i in range(2):
        src = f"{prefix}_{i}.json"
        data = read(f"{prefix}_intact_{i}.json")
        assert data["control"] == hashlib.sha256((ROOT / src).read_bytes()).hexdigest()
        assert (
            data["plan"]
            == hashlib.sha256((ROOT / "REPAIR_PRACTICE.md").read_bytes()).hexdigest()
        )
        assert set(data["runs"]) == set(read(src)["runs"])
        raw.update(read(src)["runs"])
        ctrl.update(data["runs"])
    for site, other in (("early", "late"), ("late", "early")):
        values = {
            k: []
            for k in (
                "missing",
                "restored",
                "ordinary_missing",
                "ordinary_restored",
                "interaction",
            )
        }
        for seed in map(str, estimate["seeds"]):
            control = ctrl[seed][site]
            base = raw[seed]["teacher"]["scores"]
            repaired = raw[seed][site + "_labels"]["scores"]
            assert len(control["train"]) == 64 and all(
                map(math.isfinite, control["train"])
            )
            for mode in (site, "both"):
                assert control["scores"][mode] == base[mode]
            for label, mode in [("missing", other), ("restored", "intact")]:
                losses = control["scores"][mode]["loss"]
                assert len(losses) == 512 and all(map(math.isfinite, losses))
                values[label].append(mean(losses) - mean(repaired[mode]["loss"]))
                values["ordinary_" + label].append(
                    mean(base[mode]["loss"]) - mean(losses)
                )
            values["interaction"].append(values["missing"][-1] - values["restored"][-1])
        for key, vals in values.items():
            r = estimate[site][key]["both"]
            paired_t(f"{prefix} {site} {key}", vals, r)
            for x, y in zip(vals, r["seeds"], strict=True):
                close(x, y)


def training_age():
    """Reconstruct age comparisons directly from individual windows."""
    result = read("repair_age_summary.json")
    seeds = list(map(str, result["seeds"]))
    assert len(seeds) == len(set(seeds)) == 8
    assert result["seeds"] == read("repair_new_summary.json")["seeds"]
    raw = {"240": {}, "960": {}}
    plan = hashlib.sha256((ROOT / "REPAIR_AGE_DESIGN.md").read_bytes()).hexdigest()
    for i in range(4):
        path = ROOT / f"repair_new_{i % 2}.json"
        later = read(f"repair_age_{i}.json")
        old = read(path.name)
        ctrl = read(f"repair_new_intact_{i % 2}.json")
        assert later["plan"] == plan and later["worker"] == i and later["steps"] == 960
        assert later["control"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert all(old[k] == later[k] for k in ("torch", "pool", "data", "cfg"))
        assert set(later["runs"]) == set(seeds[i::4])
        for seed, group in later["runs"].items():
            prior = old["runs"][seed]
            for site in ("early", "late"):
                prior[site + "_ordinary"] = ctrl["runs"][seed][site]
            t = group["teacher"]
            assert (
                len(t["train"]) == 960 and t["train"][:240] == prior["teacher"]["train"]
            )
            assert t["init"] == prior["teacher"]["init"]
            assert all(
                len(entry["train"]) == 64
                for key, entry in group.items()
                if key != "teacher"
            )
            raw["240"][seed] = prior
            raw["960"][seed] = group

    def compute(group, site, cut):
        def avg(model, mode=cut, metric="loss"):
            name = "teacher" if model == "teacher" else site + "_" + model
            row = group[name]["scores"][mode][metric]
            assert len(row) == 512 and all(map(math.isfinite, row))
            return mean(row)

        base = avg("teacher")
        intact = avg("teacher", "intact")
        gain = {m: base - avg(m) for m in ("ordinary", "labels", "matrix")}
        costs = {m: avg(m, "intact") - intact for m in gain}
        teacher_kl = avg("teacher", cut, "kl")
        return {
            **gain,
            "teacher": intact,
            "damage": base - intact,
            "ordinary_intact": -costs["ordinary"],
            "label_lead": gain["labels"] - gain["matrix"],
            "practice": gain["labels"] - gain["ordinary"],
            "restored": costs["ordinary"] - costs["labels"],
            "interaction": (avg("ordinary") - avg("ordinary", "intact"))
            - (avg("labels") - avg("labels", "intact")),
            "label_cost": costs["labels"],
            "matrix_cost": costs["matrix"],
            "label_residual": avg("labels") - intact,
            "matrix_residual": avg("matrix") - intact,
            "matrix_kl": teacher_kl - avg("matrix", cut, "kl"),
            "label_kl": teacher_kl - avg("labels", cut, "kl"),
        }

    vals = {}
    for step, groups in raw.items():
        vals[step] = {}
        for site, cut in (("early", "late"), ("late", "early")):
            vals[step][site] = [compute(groups[s], site, cut) for s in seeds]
        z = vals[step]
        z["average"] = [
            {k: mean((a[k], b[k])) for k in a}
            for a, b in zip(z["early"], z["late"], strict=True)
        ]
    vals["change"] = {
        site: [
            {k: a[k] - b[k] for k in a}
            for a, b in zip(vals["240"][site], vals["960"][site], strict=True)
        ]
        for site in vals["240"]
    }
    for step, sites in vals.items():
        for site, rows in sites.items():
            assert set(rows[0]) == set(result[step][site])
            for key in rows[0]:
                v = [r[key] for r in rows]
                ref = result[step][site][key]["both"]
                paired_t(f"{step} {site} {key}", v, ref)
                for a, b in zip(v, ref["seeds"], strict=True):
                    close(a, b)
        if step != "change":
            g = result[step]["average"]
            d = result[step]["decisions"]
            assert d["specific"] == all(
                g[k]["both"]["lo"] > 0 for k in ("practice", "interaction")
            )
            assert d["useful"] == (
                d["specific"]
                and g["labels"]["both"]["lo"] > 0
                and g["label_cost"]["both"]["hi"] < 0.010
            )
            assert d["partial"] == (
                g["matrix"]["both"]["lo"] > 0
                and g["matrix_kl"]["both"]["lo"] > 0
                and g["matrix_cost"]["both"]["hi"] < 0.010
            )
            assert d["full"] == (
                d["partial"] and g["matrix_residual"]["both"]["hi"] < 0.001
            )
    assert result["shrinks"] == all(
        result["change"]["average"][k]["both"]["lo"] > 0
        for k in ("teacher", "ordinary")
    )
    assert result["reversal"] == (
        result["240"]["average"]["label_lead"]["both"]["lo"] > 0
        and result["960"]["average"]["label_lead"]["both"]["hi"] < 0
    )


def replay():
    """Rebuild the recent-replay results from archived and new loss vectors."""
    result = read("replay_summary.json")
    assert result["seeds"] == read("repair_age_summary.json")["seeds"]
    seeds = list(map(str, result["seeds"]))
    raw = {}
    historical = {"240": {}, "960": {}}
    plan = hashlib.sha256((ROOT / "REPLAY_DESIGN.md").read_bytes()).hexdigest()
    for i in range(4):
        r = read(f"replay_{i}.json")
        assert r["plan"] == plan and r["worker"] == i
        assert set(r["runs"]) == set(seeds[i::4])
        names = [
            f"repair_age_{i}.json",
            f"repair_new_{i % 2}.json",
            f"repair_new_intact_{i % 2}.json",
        ]
        assert r["sources"] == {
            n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names
        }
        late, prior, ctrl = map(read, names)
        assert all(r[k] == prior[k] == late[k] for k in ("data", "pool", "torch"))
        for seed, group in r["runs"].items():
            for end in ("64", "240"):
                assert group["240"][end]["batch_sha"] == group["960"][end]["batch_sha"]
            assert (
                group["960"]["64"]["batch_sha"]
                == late["runs"][seed]["teacher"]["repair_batches"]
            )
            raw[seed] = group
            historical["960"][seed] = late["runs"][seed]
            historical["240"][seed] = prior["runs"][seed]
            for site in ("early", "late"):
                historical["240"][seed][site + "_ordinary"] = ctrl["runs"][seed][site]

    def readloss(row):
        assert len(row) == 512 and all(math.isfinite(x) and x >= 0 for x in row)
        return mean(row)

    def measures(seed, step, end, site, cut):
        a = historical[step][seed]
        block = raw[seed][step][end]

        def loss(kind, access):
            arm = site + "_" + kind
            if end == "64":
                return readloss(a[arm]["scores"][access]["loss"])
            assert len(block[arm]["train"]) == 64 and all(
                map(math.isfinite, block[arm]["train"])
            )
            return readloss(block[arm]["scores"][access])

        teacher = a["teacher"]["scores"]
        full = readloss(teacher["intact"]["loss"])
        missing = readloss(teacher[cut]["loss"])
        label = loss("labels", cut)
        ordinary = loss("ordinary", cut)
        restored = loss("labels", "intact")
        normal = loss("ordinary", "intact")
        return {
            "saving": missing - label,
            "ordinary": missing - ordinary,
            "practice": ordinary - label,
            "restored": normal - restored,
            "interaction": (ordinary - normal) - (label - restored),
            "residual": label - full,
            "cost": restored - full,
            "ordinary_cost": normal - full,
        }

    rows = {}
    for step, ends in [("240", ("64", "240")), ("960", ("64", "240", "960"))]:
        for end in ends:
            d = {}
            for site, cut in (("early", "late"), ("late", "early")):
                d[site] = [measures(s, step, end, site, cut) for s in seeds]
            d["average"] = [
                {k: (a[k] + b[k]) / 2 for k in a}
                for a, b in zip(d["early"], d["late"], strict=True)
            ]
            d["before"] = []
            for s in seeds:
                b = raw[s][step][end]["before"]
                assert all(len(b[m]) == 128 for m in ("intact", "early", "late"))
                d["before"].append(
                    {
                        "intact": mean(b["intact"]),
                        "damaged": mean(b["early"] + b["late"]),
                    }
                )
            rows[step + "_" + end] = d
    checks = result["decisions"]
    for k in rows:
        a = result[k]["average"]
        assert checks[k] == (
            all(a[j]["both"]["lo"] > 0 for j in ("practice", "interaction", "saving"))
            and a["cost"]["both"]["hi"] < 0.010
        )
    for k, left, right in [
        ("recent", "960_960", "960_64"),
        ("earlier", "240_240", "240_64"),
        ("fixed", "960_240", "960_64"),
        ("fade", "earlier", "fixed"),
    ]:
        rows[k] = {
            site: [
                {j: a[j] - b[j] for j in a}
                for a, b in zip(rows[left][site], rows[right][site], strict=True)
            ]
            for site in rows[left]
        }
    for k, groups in rows.items():
        for site, values in groups.items():
            for metric in values[0]:
                v = [r[metric] for r in values]
                ref = (
                    result["before"][k][metric]
                    if site == "before"
                    else result[k][site][metric]["both"]
                )
                paired_t(f"Replay {k} {site} {metric}", v, ref)
                for x, y in zip(v, ref["seeds"], strict=True):
                    close(x, y)
    z = result["recent"]["average"]
    assert checks["better"] == (z["saving"]["both"]["lo"] > 0)
    assert checks["worse"] == (z["saving"]["both"]["hi"] < 0)
    assert checks["specific"] == all(
        z[j]["both"]["lo"] > 0 for j in ("saving", "practice", "interaction")
    )
    assert checks["negligible"] == (
        result["960_960"]["average"]["residual"]["both"]["hi"] < 0.001
    )


def replay_content():
    """Check all paired texts, then recompute the full and leave-one-out panels."""
    stats = read("replay_content_summary.json")
    seeds = list(map(str, read("replay_summary.json")["seeds"]))
    plan = hashlib.sha256((ROOT / "REPLAY_CONTENT.md").read_bytes()).hexdigest()
    raw, original = {}, {}
    for i in range(4):
        original.update(read(f"replay_{i}.json")["runs"])
        if i < 2:
            data = read(f"replay_content_{i}.json")
            assert set(data["runs"]) == set(seeds[i::2]) and data["plan"] == plan
            assert data["pool"] == read(f"replay_{i}.json")["pool"]
            raw.update(data["runs"])
    losses = {}
    for step, ends in [("240", ("64", "240")), ("960", ("64", "240", "960"))]:
        for end in ends:
            key = step + "_" + end
            losses[key] = {}
            matches = 0
            for source in seeds:
                block = original[source][step][end]
                for model in seeds:
                    r = raw[model][step]["blocks"][end][source]
                    assert (
                        r["batch_sha"] == block["batch_sha"] and len(r["loss"]) == 128
                    )
                    assert 0 <= r["matches"] <= 128
                    if source == model:
                        assert (
                            r["loss"] == block["before"]["intact"]
                            and r["matches"] == 128
                        )
                    else:
                        matches += r["matches"]
                    losses[key][source, model] = mean(r["loss"])
            assert (
                matches == stats[key]["matches"] and stats[key]["total"] == 8 * 7 * 128
            )
    for omit in [None] + seeds:
        vals = {}
        for key, x in losses.items():
            own = mean(v for (s, m), v in x.items() if s == m and s != omit)
            other = mean(v for (s, m), v in x.items() if s != m and omit not in (s, m))
            vals[key] = [own, other, other - own]
        for k, a, b in [
            ("recent", "960_960", "960_64"),
            ("earlier", "240_240", "240_64"),
            ("fixed", "960_240", "960_64"),
            ("fade", "earlier", "fixed"),
        ]:
            vals[k] = [x - y for x, y in zip(vals[a], vals[b], strict=True)]
        for k, v in vals.items():
            if omit is None:
                for name, x in zip(("own", "peer", "advantage"), v, strict=True):
                    close(x, stats[k][name])
            else:
                close(v[-1], stats[k]["without_one"][seeds.index(omit)])
    print("Cross-model replay losses and all leave-one-out contrasts verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep integrity checks enabled")
    verify_integrity()
    training()
    codebooks()
    checkpoints()
    choices()
    steer()
    steer(True)
    repair(False)
    repair(True)
    practice(False)
    practice(True)
    training_age()
    replay()
    replay_content()
    print("Selected score comparisons verified.")
