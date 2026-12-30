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


def _strip_comments(tex):
    return re.sub(r"(?<!\\)((?:\\\\)*)%[^\n]*", r"\1", tex)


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
                            f"{reduction('archive_full'):.2f}%", "0.5"], "Abstract")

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
    schedule = tex.split(r"\subsection{Matched training schedule}")[-1].split(r"\begin{table}")[0]
    for detail in (f"{warmup} warmup steps", f"step {total:,}", f"step {stop:,}",
                   f"{stop * tokens_per_step:,} tokens", rf"{100*scale:.2f}\% of peak"):
        rows.require(detail in schedule, f"Learning rate schedule missing {detail}")

    # Section 4.2 gradient-switch summary prose
    cont_data = _load("paper/continuation_results.json")
    sw = cont_data["switches"]
    d_vs_str = [sw[f"switch_{st}_strength_{tg}"]["primary"] - sw[f"switch_{st}_direction_{tg}"]["primary"]
                for st in (1220, 5950) for tg in ("D01", "D02")]
    d_vs_on = [sw[f"switch_{st}_on_{tg}"]["primary"] - sw[f"switch_{st}_direction_{tg}"]["primary"]
               for st in (1220, 5950) for tg in ("D01", "D02")]
    str_ci = cont_data["intervals"]["switch_5950_strength_D02"]["primary"]
    sec42 = tex.split(r"\subsection{Results and interpretation}")[-1].split(r"\textbf{What remains unresolved.}")[0]
    _decimals(sec42, [
        f"{str_ci[0]:+.6f}", f"{str_ci[1]:+.6f}",
        f"{min(d_vs_str):.5f}", f"{max(d_vs_str):.5f}",
        f"{min(d_vs_on):.5f}", f"{max(d_vs_on):.5f}",
    ], "Gradient switch interpretation")

    # Section 5.1 16K context decomposition prose and 4K position-shifted reversals
    clean16 = _load("paper/clean_validation_16k.json")
    c200 = clean16["contrasts"]["200m_3seed_signed_minus_base"]["ssmax_1.0"]
    m16 = clean16["models"]
    eng_pairs = (("B02", "B01"), ("B04", "B03"), ("B06", "B05"))
    eng_rf_diffs = [
        sum(
            (m16[s]["ssmax_1.0"]["eng"]["by_len"]["16384"]["per_span_bpb"][i]
             - m16[s]["ssmax_1.0"]["eng"]["foreign_control"]["per_span_foreign_bpb"][i])
            - (m16[b]["ssmax_1.0"]["eng"]["by_len"]["16384"]["per_span_bpb"][i]
               - m16[b]["ssmax_1.0"]["eng"]["foreign_control"]["per_span_foreign_bpb"][i])
            for s, b in eng_pairs
        ) / len(eng_pairs)
        for i in range(7)
    ]
    eng_r_diffs = [
        sum(
            m16[s]["ssmax_1.0"]["eng"]["by_len"]["16384"]["per_span_bpb"][i]
            - m16[b]["ssmax_1.0"]["eng"]["by_len"]["16384"]["per_span_bpb"][i]
            for s, b in eng_pairs
        ) / len(eng_pairs)
        for i in range(7)
    ]
    ctx_sec = following("context")[0].split(r"\subsection{Exact retrieval}")[0]
    code_ci = c200["code"]["seed_averaged_16384"]["paired_doc_ci95"]
    eng_ci = c200["eng"]["seed_averaged_16384"]["paired_doc_ci95"]
    code_rs = c200["code"]["seed_averaged_real_minus_short_16k"]
    eng_rs = c200["eng"]["seed_averaged_real_minus_short_16k"]
    eff = cont_data["effects"]
    def _rs_raw(dom, tags):
        n_d = m16[tags[0]]["ssmax_1.0"][dom]["n_docs"]
        return sum(
            m16[t]["ssmax_1.0"][dom]["by_len"]["16384"]["per_span_bpb"][i]
            - m16[t]["ssmax_1.0"][dom]["by_len"]["1024"]["per_span_bpb"][i]
            for t in tags for i in range(n_d)
        ) / (len(tags) * n_d)

    base_tags, signed_tags = ("B01", "B03", "B05"), ("B02", "B04", "B06")
    code_b_rs, eng_b_rs = _rs_raw("code", base_tags), _rs_raw("eng", base_tags)
    code_s_rs, eng_s_rs = _rs_raw("code", signed_tags), _rs_raw("eng", signed_tags)
    ctx_expected = [
        f"{sum(eng_rf_diffs)/len(eng_rf_diffs):+.5f}",
        f"{code_ci[0]:+.4f}", f"{code_ci[1]:+.4f}",
        f"{eng_ci[0]:+.4f}", f"{eng_ci[1]:+.4f}",
        *(f"{c200['code']['per_seed_16384'][s]['a_minus_b']:+.4f}" for s in rows.SEEDS),
        f"{min(eng_r_diffs):+.5f}", f"{max(eng_r_diffs):+.5f}",
        f"{c200['eng']['per_seed_16384']['42']['a_minus_b']:+.4f}",
        f"{code_b_rs:+.5f}", f"{eng_b_rs:+.5f}",
        f"{code_s_rs:+.5f}", f"{eng_s_rs:+.5f}",
        f"{code_s_rs - code_b_rs:+.5f}", *(f"{v:+.5f}" for v in code_rs["paired_doc_ci95"]),
        f"{eng_s_rs - eng_b_rs:+.5f}", *(f"{v:+.5f}" for v in eng_rs["paired_doc_ci95"]),
    ]
    _decimals(ctx_sec, ctx_expected, "16K context prose")
    ctx_limits = following("context")[1].split(r"\subsection{Exact retrieval}")[0]
    _decimals(ctx_limits, [
        f"{eff['B02-B01']['6103']['code']['interference']:+.5f}",
        f"{eff['B04-B03']['6103']['code']['interference']:+.5f}",
        f"{eff['B02-B01']['6103']['eng']['interference']:+.5f}",
        f"{eff['B04-B03']['6103']['eng']['interference']:+.5f}",
    ], "4K prefix replacement limits")

    # Section 5.2 exact retrieval prose
    swla200 = _load("paper/swla_niah_200m_signed.json")["summary"]["by_arm"]
    nll_gap = swla200["signed"]["swla_fixed_logn"]["16384"]["mean_target_nll"] - swla200["base"]["swla_fixed_logn"]["16384"]["mean_target_nll"]
    nll_swla_delta = swla200["signed"]["swla_fixed_logn"]["16384"]["mean_target_nll"] - swla200["signed"]["fixed_logn"]["16384"]["mean_target_nll"]
    needles_prose = following("needles")[0].split(r"\section{Related work}")[0]
    _decimals(needles_prose, [f"{nll_gap:.2f}", f"{nll_swla_delta:.2f}"], "16K retrieval prose")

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

    # Appendix B effective-rank correlation prose
    v0_data = _load("paper/v0_mechanism_200m.json")["arms"]
    cvx_data = _load("paper/convex_200m.json")
    arm_ranks, arm_losses, c_ranks, c_losses = [], [], [], []
    for arm in rows.ARMS:
        if arm == "convex":
            r3 = [cvx_data["seeds"][s]["v0_mechanism"]["v0_eff_rank"] for s in rows.SEEDS]
            l3 = [cvx_data["seeds"][s]["hold200"]["full_mean"] for s in rows.SEEDS]
        else:
            r3 = [v0_data[arm]["seeds"][s]["v0_eff_rank"] for s in rows.SEEDS]
            l3 = [main[arm]["seeds"][s]["mean"] for s in rows.SEEDS]
        rm, lm = sum(r3) / len(r3), sum(l3) / len(l3)
        arm_ranks.append(rm)
        arm_losses.append(lm)
        c_ranks.extend(x - rm for x in r3)
        c_losses.extend(x - lm for x in l3)

    def _pearson(xs, ys):
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return num / den

    v0_prose = following("v0_mech_200m")[0].split(r"\section{Context panels")[0]
    _decimals(v0_prose, [f"{_pearson(arm_ranks, arm_losses):+.3f}", f"{_pearson(c_ranks, c_losses):+.3f}"],
              "Effective rank correlations")

    # Appendix D.1 LAMBADA repetition prose
    slices = _load("paper/preflight_slices.json")
    rep_prose = following("repetition")[0].split(r"\subsection{Perplexity")[0]
    rep_first_para = rep_prose.split("\n\n")[1]
    u68 = f"{slices['68m_s137']['lambada']['unseen']['acc_pp']['mean']:.2f}"
    u164 = f"{slices['164m_s42']['lambada']['unseen']['acc_pp']['mean']:.2f}"
    rows.require(u68 == u164, f"LAMBADA unseen gains disagree across scales: {u68} vs {u164}")
    _decimals(rep_first_para, [
        f"{slices['68m_s137']['lambada']['repeated']['acc_pp']['mean']:.2f}",
        f"{slices['164m_s42']['lambada']['repeated']['acc_pp']['mean']:.2f}",
        u68,
    ], "LAMBADA repetition prose")

    # Appendix E L4 decode timing, memory, and agreement prose
    l4 = _load("paper/decode_bench_cuda_v2.json")
    b16 = l4["pairs"]["164M (s42)"]["anchor"]["by_batch"]["16"]["16384"]
    b1 = l4["pairs"]["164M (s42)"]["anchor"]["by_batch"]["1"]["16384"]
    speedup = b16["fused_absorbed"]["median_tok_per_s"] / b16["eager"]["median_tok_per_s"]
    e16_s = max(t["cuda_peaks"]["steady_decode"]["allocated_bytes"] for t in b16["eager"]["trials"])
    a16_s = max(t["cuda_peaks"]["steady_decode"]["allocated_bytes"] for t in b16["fused_absorbed"]["trials"])
    e16_c = max(t["cuda_peaks"]["synthetic_run"]["allocated_bytes"] for t in b16["eager"]["trials"])
    a16_c = max(t["cuda_peaks"]["synthetic_run"]["allocated_bytes"] for t in b16["fused_absorbed"]["trials"])
    e1_s = max(t["cuda_peaks"]["steady_decode"]["allocated_bytes"] for t in b1["eager"]["trials"])
    a1_s = max(t["cuda_peaks"]["steady_decode"]["allocated_bytes"] for t in b1["fused_absorbed"]["trials"])
    l4_hits = l4_rows = 0
    l4_kls = []
    l4_max_diff = 0.0
    for pair in l4["pairs"].values():
        for role in ("kimi", "anchor"):
            for by_l in pair[role]["by_batch"].values():
                for cell in by_l.values():
                    v = cell["fused_absorbed"]["validation_timed_dtype"]
                    l4_hits += v["argmax_matches"]
                    l4_rows += v["rows"]
                    l4_max_diff = max(l4_max_diff, v["max_abs_logit_diff"])
                    for row in v["kl_eager_to_mode_nats"]:
                        l4_kls.extend(row)
    l4_kls.sort()
    mid = len(l4_kls) // 2
    med_kl = (l4_kls[mid - 1] + l4_kls[mid]) / 2 if len(l4_kls) % 2 == 0 else l4_kls[mid]
    l4_paras = following("decode_l4")
    _decimals(l4_paras[1], [
        f"{speedup:.2f}",
        f"{100 * (1 - a16_s / e16_s):.1f}%",
        f"{100 * (1 - a16_c / e16_c):.1f}%",
        f"{(a1_s - e1_s) / (1024 * 1024):.1f}",
    ], "L4 timing and memory prose")
    _decimals(l4_paras[2].split(r"\begin{table}")[0], [
        f"{100 * l4_hits / l4_rows:.1f}%",
        f"{med_kl:.4f}",
        f"{l4_max_diff:.2f}",
    ], "L4 numerical agreement prose")


def verify_paper(tex):
    """Raise ValueError on an inconsistent row or headline, including under python -O."""
    tex = _strip_comments(tex)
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
    normalized = _cell(_strip_comments(tex))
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
    hint = "" if required else " Use --require-checkpoints to require all five."
    print(f"[INFO] Verified {len(expected_ckpts)-len(missing)}/{len(expected_ckpts)} local checkpoint files.{hint}")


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
