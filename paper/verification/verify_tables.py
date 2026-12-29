"""Check ordered TeX table bodies against the released JSON summaries.

This does not rerun checkpoints or independently reproduce the underlying
evaluations. The abstract and provenance checks are scoped separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import feedback
    from . import table_rows as rows
    from . import revision_rows, tier_tables
else:
    import feedback
    import table_rows as rows
    import revision_rows, tier_tables

REPO = Path(__file__).resolve().parent.parent


def _load(rel):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def _cell(value):
    """Strip font/spacing commands, leaving complete labels, numbers and units."""
    value = re.sub(r"\\cite[pt]?\{[^}]+\}", "", value)
    value = re.sub(r"\\(?:textbf|mathbf|texttt|mathrm|text)\{", "", value)
    value = value.replace(r"\%", "%").replace(r"\_", "_")
    return re.sub(r"[{}$\s]", "", value)


def _tables(tex):
    tables = {}
    for table in re.findall(r"\\begin\{table\}(.*?)\\end\{table\}", tex, re.DOTALL):
        labels = re.findall(r"\\label\{tab:([^}]+)\}", table)
        rows.require(len(labels) == 1, f"Expected one label in each table, found {labels}")
        label = labels[0]
        rows.require(label not in tables, f"Duplicate table {label}")
        parts = re.findall(r"\\toprule(.*?)\\midrule(.*?)\\bottomrule", table, re.DOTALL)
        rows.require(len(parts) == 1, f"Malformed table {label}")
        tables[label] = parts[0]
    return tables


def _ordered(label, body, expected):
    actual = []
    for line in body.replace(r"\midrule", "").strip().split(r"\\"):
        line = line.strip()
        if not line or (label == "stage3" and line.startswith(r"\multicolumn{7}") and "&" not in line):
            continue
        actual.append([_cell(v) for v in line.split("&")])
    expected = list(expected)
    rows.require(len(actual) == len(expected),
                 f"{label} has {len(actual)} rows, expected {len(expected)}")
    for row_number, (row, cells) in enumerate(zip(actual, expected), start=1):
        where = f"{label} row {row_number} ({cells[0] or cells[1]})"
        rows.require(len(row) == len(cells), f"{where} has {len(row)} cells, expected {len(cells)}")
        for column, (got, want) in enumerate(zip(row, cells), start=1):
            rows.require(got == _cell(want), f"{where} column {column}: expected {want!r}, got {got!r}")


def _expected(main, tier):
    models = {}
    for stage in ("stage2_ablation", "stage2_nohh", "stage3_chinchilla", "stage4_scaling", "stage5_qwen_anchor"):
        for record in _load(f"rung2_gpu/{stage}_results.json")["models"]:
            tag = record["tag"]
            rows.require(tag not in models, f"Duplicate model {tag}")
            models[tag] = record
    rope = _load("paper/rope_tf_1b.json")
    convex = _load("paper/convex_200m.json")
    return {
        "context": revision_rows.context(),
        "needles": revision_rows.needles(),
        "repetition": revision_rows.repetition(tier=tier),
        "decode_l4": revision_rows.decode_l4(),
        "stage3": rows.stage3(models, rope),
        "scaling": rows.scaling(models),
        "ablation": rows.ablation(models),
        "clean_single_doc": rows.single_doc(_load("paper/clean_single_doc_68m_164m.json"), rope),
        "zeroshot": rows.zeroshot(_load("paper/zeroshot_eval.json"), tier["a6_lambada"], rope),
        "swla_niah": rows.swla(_load("paper/swla_niah.json")),
        "cont200": rows.main_scores(main, convex),
        "switches": rows.switches(_load("paper/continuation_results.json")["switches"]),
        "factorial2x2": rows.factorial(_load("paper/factorial_2x2_200m.json"), main),
        "v0_mech_200m": rows.mechanism(_load("paper/v0_mechanism_200m.json"), convex),
        "decode": rows.decode(_load("paper/decode_bench_cuda.json")),
    }


# Include headers because a changed column label can reverse a result even
# when the body still agrees byte for byte with the generated numbers.
HEADINGS = {
    "context": r"Domain and contrast & Documents & S & F-S & R-F & R",
    "needles": r"Scaling & Seed & Base hits & Signed hits & Base NLL & Signed NLL & \Delta NLL",
    "repetition": "Scale & Base hits & Bundle hits & Repeated (4235) & Unseen (918) & Total gain",
    "decode_l4": "Model & Eager tok/s & Absorbed tok/s & Eager MiB & Absorbed MiB & Agreement",
    "stage3": r"Model (Seed) & Code 1K & Code 8K & Code 16K (t) & Eng 8K (t) & LAMB (500) & MiB / tok/s^\dagger",
    "scaling": "Scale/Opt & Model (Seed) & C-1K & C-4K & C-8K & C-16K (t) & E-8K (t) & LAMB (500) & HS",
    "ablation": r"Variant & Code 1K & Code 8K & Code 16K (t) & Eng 8K (t) & S_3 L=64^\dagger & tok/s",
    "a1_a3": r"Pair / Domain & Condition & 1K & 4K & 8K & 16K & 16K \Delta vs.\ Unscaled Kimi",
    "clean_single_doc": r"Pair / Domain & Condition & 1K & 4K & 8K & 16K & 1K\!\to\!16K & 16K Fgn & Real>Fgn",
    "a2_a4": (r"Intervention / Metric (8K Code) & \multicolumn{2}{c}{AnchorKDA 68M (s137)} & "
              r"\multicolumn{2}{c}{AnchorKDA 164M (s42)} & \multicolumn{2}{c}{AnchorGDN 68M (s42)}"),
    "slopes": "Model and domain & Clip & Negatives to 1 & Random to 1 & Beyond 1K & Full replacement",
    "zeroshot": "Scale & Model & WT-103 (bpb) & LAMB (5,153) & PIQA & HS (2K) & ARC-E & WinoG",
    "swla_niah": "Checkpoint & Inference Condition & 1K Acc (NLL) & 4K Acc (NLL) & 8K Acc (NLL) & 16K Acc (NLL)",
    "cont200": r"Model & Seed 42 & Seed 137 & Seed 2026 & Python & English & Mean & \Delta vs.\ Base",
    "switches": "Change to direct gradient at v^(0) & 40M (s42) & 40M (s137) & 195M (s42) & 195M (s137)",
    "factorial2x2": "Arm (3-Seed Mean, 200M) & 1K Full & 1K Legacy & C-16K Nat. & C-16K Fix. & E-16K Nat. & E-16K Fix.",
    "v0_mech_200m": (r"Arm (3-Seed) & v^(0) RMS & Eff.\ Rk & Tok.\ Cos & vs.\ Base & "
                     "Raw Cos & Mix Cos & Cross C & Energy R & corr(g,c)"),
    "decode": (r"Checkpoint & Mode & \multicolumn{2}{c}{B=1 (tok/s)} & \multicolumn{4}{c}{Batched B=16 (tok/s)}"
               r" & \multicolumn{2}{c}{16K B=16 (MiB)} & FP32 Err \\"
               r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(lr){9-10}"
               r" & & 1K & 16K & 1K & 4K & 8K & 16K & State & Peak &"),
}


def _decimals(text, expected, scope):
    actual = re.findall(r"[+-]?\d+\.\d+%?", text.replace(r"\%", "%"))
    rows.require(actual == expected, f"{scope} decimals: expected {expected}, found {actual}")


def _prose(tex, main):
    """Check selected result passages in order, not document-wide substrings."""
    audit = _load("output/audit-6533737/filtered.json")
    base = main["baseline"]["mean_3seed"]
    signed = main["signed"]["mean_3seed"]
    gain = 100 * (1 - signed / base)

    def reduction(mask):
        result = audit[mask]
        return 100 * (1 - result["signed"]["mean"] / result["base"]["mean"])

    sections = re.findall(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    rows.require(len(sections) == 1, "Expected exactly one abstract")
    detached = main["detached"]["mean_3seed"]
    _decimals(sections[0], [f"{detached:.5f}", f"{signed:.5f}", f"{base:.5f}", f"{gain:.2f}%",
                            f"{reduction('archive_full'):.2f}%"], "Abstract")

    def following(label):
        start = tex.index(r"\label{tab:" + label + "}")
        return tex[tex.index(r"\end{table}", start):].split(r"\paragraph")

    original = audit["original"]
    for arm, record in main.items():
        name = "base" if arm == "baseline" else arm
        rows.require(abs(record["mean_3seed"] - original[name]["mean"]) < 1e-10,
                     f"Independent audit and main study disagree for {arm}")
    trajectory = _load("paper/trajectory.json")
    steps = trajectory["summary"]["all_windows"]["steps"]
    early = steps["1220"]["arms"]
    early_gap = early["detached"]["mean_3seed"] - early["signed"]["mean_3seed"]
    feedback.verify_switches(_load("paper/switch_logs.json"), _load("paper/continuation_results.json"))
    probes = _load("paper/gradient_update_probe.json")
    for tag in ("D01","D02"):
        values = sorted(x["total_over_ordinary"] for x in probes[tag]["spans"])
        rows.require(len(values)==8 and math.isclose(sum(values[3:5])/2,
                     probes[tag]["medians"]["total_over_ordinary"]), "Pilot gradient ratios")
    clause = tex.split("the median ratio")[-1].split("for the two Detached checkpoints")[0]
    _decimals(clause, [f"{probes[t]['medians']['total_over_ordinary']:.2f}" for t in ("D01","D02")],
              "Pilot gradient ratios")
    seeds, sd, domains, interval = feedback.primary_contrast(trajectory)
    scores = [f"{detached:.5f}", f"{early_gap:.5f}", f"{detached-signed:.5f}",
              *(f"{v:+.5f}" for v in seeds), f"{sd:.5f}",
              *(f"{v:+.5f}" for v in (*domains,*interval)),
              f"{base-signed:.5f}", f"{gain:.2f}%"]
    for seed in rows.SEEDS:
        delta = main["signed"]["seeds"][seed]["mean"] - main["baseline"]["seeds"][seed]["mean"]
        scores.append(f"{delta:+.6f}")
    scores.extend(f"{v:+.5f}" for v in original["signed"]["conditional_block_ci95"])
    scores.append(f"{2/2**len(rows.SEEDS):.2f}")
    scores.extend(f"{original[arm]['share_signed_pct']:.1f}%" for arm in ("static", "convex", "half_tanh"))
    for seed in rows.SEEDS:
        for domain in ("code", "eng"):
            rows.require(main["signed"]["seeds"][seed][domain] < main["detached"]["seeds"][seed][domain],
                         f"Signed vs Detached ordering for {domain}, seed {seed}")
    paragraphs = following("cont200")
    _decimals(paragraphs[0], scores, "Main 200M results")

    filtered = audit["archive_full"]
    sensitivity = [f'{filtered["detached"]["mean"] - filtered["signed"]["mean"]:.5f}']
    for mask in ("archive_target", "archive_full"):
        sensitivity.extend(f"{audit[mask][arm]['mean']:.6f}" for arm in ("base", "signed"))
        sensitivity.append(f"{reduction(mask):.3f}%")
    sensitivity.append(f"{reduction('sampled_target'):.3f}%")
    _decimals(paragraphs[1], sensitivity, "Overlap sensitivity")

    deltas = [steps[str(step)]["deltas_vs_baseline"] for step in (1220, 3662, 6103)]
    expected = [f"{d['detached']['mean_3seed']:+.5f}" for d in deltas]
    expected.extend(f"{-d['signed']['mean_3seed']:.5f}" for d in deltas)
    trajectory_para = paragraphs[2].split("\n\n")[0]
    _decimals(trajectory_para, expected, "Training trajectory")

    late = _load("paper/continuation_results.json")["main"]
    gaps = [late[b]["5950"]["primary"] - late[d]["5950"]["primary"]
            for b, d in (("B01", "D01"), ("B03", "D02"))]
    filtered_last = trajectory["summary"]["full_window_filtered"]["steps"]["6103"]
    gaps.append(filtered_last["deltas_vs_baseline"]["detached"]["mean_3seed"])
    _decimals(paragraphs[2].split("\n\n")[1], [f"{gap:.5f}" for gap in gaps], "Late trajectory")

    tokens_per_step = 4 * 8 * 1024
    stop, total, warmup = 200_000_000 // tokens_per_step, 1_000_000_000 // tokens_per_step, 400
    progress = (stop - warmup) / (total - warmup)
    scale = .05 + .95 * (1 + math.cos(math.pi * progress)) / 2
    logged = _load("paper/option_b_results.json")["meta"]["seed_signatures_step6103"]
    for seed in rows.SEEDS:
        signature = trajectory["provenance"]["seed_signatures"][seed]
        rows.require(math.isclose(logged[seed]["lr_scale"], scale, abs_tol=1e-12)
                     and logged[seed]["shared_sha256"] == signature["shared_sha256"]
                     and logged[seed]["batch_sha256"] == signature["batch_sha256_by_step"][str(stop)],
                     f"Training log disagrees with trajectory or schedule for seed {seed}")
    schedule = tex.split(r"\paragraph{Matching and schedule.}")[-1].split(r"\begin{table}")[0]
    for detail in (f"{warmup} warmup steps", f"step {total:,}", f"step {stop:,}",
                   f"{stop * tokens_per_step:,} tokens", rf"{100*scale:.2f}\% of peak"):
        rows.require(detail in schedule, f"Learning rate schedule missing {detail}")

    factorial = _load("paper/factorial_2x2_200m.json")
    # Use the per-seed precision for interaction and shares, including 94.3498%.
    def arm_mean(arm):
        return sum(factorial["seeds"][s]["hold200"][arm]["full_mean"] for s in rows.SEEDS) / len(rows.SEEDS)

    both, logn = arm_mean("signed_logn"), arm_mean("logn")
    expected = [f"{100*(base-signed)/(base-both):.1f}%", f"{100*(base-logn)/(base-both):.1f}%",
                f"{both+base-signed-logn:+.6f}", f"{signed-both:.6f}"]
    for dom in ("code", "eng"):
        # The paper reports combined minus signed, opposite the stored contrast.
        diff = factorial["clean_single_doc_16k_contrasts"][dom]["signed_fixed_minus_signed_logn_fixed_16k"]
        lo, hi = diff["ci95"]
        expected.extend(f"{v:+.6f}" for v in (-diff["mean_diff"], -hi, -lo))
    filtered = _load("output/audit-6533737/report.json")["sensitivity"]
    for dom in ("code", "eng"):
        diff = filtered["single_" + dom]["200m_signed_vs_base_fixed_filtered"]
        expected.extend(f"{v:+.5f}" for v in (diff["a_minus_b"], *diff["paired_doc_ci95"]))
    _decimals(following("factorial2x2")[0], expected, "Factorial contrasts")


def verify_paper(tex):
    """Raise ValueError on an inconsistent row or headline, including under python -O."""
    tex = re.sub(r"(?<!\\)%[^\n]*", "", tex)
    tables = _tables(tex)
    rows.require(tables.keys() == HEADINGS.keys(), f"Unexpected or missing tables: {tables.keys() ^ HEADINGS.keys()}")
    for label, (heading, _) in tables.items():
        rows.require(_cell(heading) == _cell(HEADINGS[label]) + r"\\", f"{label} column headings differ")
    main = _load("paper/option_b_results.json")["main_200m_3seed"]
    tier = _load("paper/tier_a_results.json")
    rows.require(tier_tables.refresh(tex, tier) == tex, "Tier A rows differ. Run paper/tier_tables.py --write.")
    for label, expected in _expected(main, tier).items():
        _ordered(label, tables[label][1], expected)
    _prose(tex, main)


def _checkpoints(tex, required):
    expected_ckpts = {
        "rung2_gpu/stage3_ckpts/kimi_kda_s137_final.pt": "df11a74ae5566d1cc757f1661b7d5c72aa66556ce6b4cd7f333997959e0c132f",
        "rung2_gpu/stage3_ckpts/nexus7_s137_final.pt": "8190d5dcbcd9963b34e73b32df093a7416ab144e42e94fbb8e149747d2fecf44",
        "rung2_gpu/stage4_ckpts/c1_150m_kimi_final.pt": "d9b29ac799698663b0a158e1cac5a1ebb22c0f33de3ba7a0bedc7e08291cb009",
        "rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt": "fa773daa0f1c3ce29cc0692a35203434cda8e4a1ac93bb05d5e604c21e11afa3",
        "rung2_gpu/stage5_ckpts/anchor_gdn_s42_final.pt": "83ad9a6d9c3e2109867fedb2d682bc7f086af2d3648189ae3d1aa9df5a055279",
    }
    # Provenance is separate from row validation. The RoPE checkpoint is
    # externally archived, so its prefix has a summary check only.
    tier = _load("paper/tier_a_results.json")
    models = tier["a2_a4_a5"]["models"]
    rope_sha = _load("paper/rope_tf_1b.json")["meta"]["ckpt_sha256"]
    normalized = _cell(re.sub(r"(?<!\\)%[^\n]*", "", tex))
    rows.require(f"transformer_rope_s42({rope_sha[:12]})" in normalized, "Missing RoPE checkpoint prefix")
    names = ("kimi_68m_s137", "anchor_68m_s137", "kimi_164m_s42", "anchor_164m_s42", "anchor_gdn_68m_s42")
    missing = []
    for (rel, digest), name in zip(expected_ckpts.items(), names, strict=True):
        p = REPO / rel
        tag = p.stem.removesuffix("_final")
        rows.require(f"{tag}({digest[:12]})" in normalized, f"Missing checkpoint prefix for {tag}")
        if name.startswith("anchor"):
            rows.require(models[name]["sha256"] == digest, f"Tier A checkpoint mismatch for {name}")
        if name != "anchor_gdn_68m_s42":
            role, pair = name.split("_", 1)
            recorded = tier["a6_lambada"]["pairs"][pair][role + "_sha256"]
            rows.require(recorded == digest, f"LAMBADA checkpoint mismatch for {name}")
        if not p.exists():
            missing.append(rel)
            continue
        with p.open("rb") as f:
            rows.require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"SHA-256 mismatch for {rel}")
    rows.require(not (required and missing), f"Missing required checkpoints: {missing}")
    print(f"[INFO] Verified {len(expected_ckpts)-len(missing)}/{len(expected_ckpts)} local checkpoint files. "
          "Use --require-checkpoints to require all five.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-checkpoints", action="store_true",
                        help="Require all five gitignored Stage 3–5 .pt files locally.")
    args = parser.parse_args(argv)
    tex = (REPO / "paper/anchor_kda.tex").read_text(encoding="utf-8")
    try:
        verify_paper(tex)
        _checkpoints(tex, args.require_checkpoints)
    except (ValueError, KeyError) as error:
        raise SystemExit(f"[FAIL] {error}") from error
    print(f"[PASS] {len(HEADINGS)} ordered LaTeX tables, selected prose, factorial intervals and exact McNemar tests.")


if __name__ == "__main__":
    main()
