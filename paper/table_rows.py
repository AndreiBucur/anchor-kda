"""Ordered display cells for the non-Tier-A tables in anchor_kda.tex.

Inputs are the released summaries. Keep the table-specific run identifiers,
metrics and display precision here, separate from the LaTeX parser.
"""
from decimal import ROUND_HALF_UP, Decimal
from math import isclose
from statistics import mean

from scipy.stats import binomtest

LENGTHS = ("1024", "4096", "8192", "16384")
SEEDS = ("42", "137", "2026")
PAIRS = ("68m_s137", "164m_s42")
ARMS = ("baseline", "detached", "static", "convex", "half_tanh", "signed")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _losses(gold, paired=None, *, scaling=False, reference=None, no_pair=False):
    cells = [f"{gold['code_bpb'][length]['val_bpb']:.4f}"
             for length in (LENGTHS[:3] if scaling else ("1024", "8192"))]
    for domain, length in (("code", "16384"), ("eng", "8192")):
        val = gold[domain + "_bpb"][length]["val_bpb"]
        if reference:
            delta = val - reference[domain + "_bpb"][length]["val_bpb"]
            suffix = f" ({delta:+.4f})"
        elif paired and paired[domain]:
            # Stage summaries round test statistics to hundredths before publication.
            z = Decimal(str(paired[domain][length]["z_score"]))
            suffix = f" ({z.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):+})"
        else:
            suffix = "" if no_pair else " (---)"
        cells.append(f"{val:.4f}" + suffix)
    return cells


def _lambada(data, n, *, stage=False, footnote=""):
    require(data.get("n_items", n) == n, "Unexpected LAMBADA sample size")
    # Recover the integer numerator before rounding a published accuracy again.
    hits = data["hits"] if "hits" in data else round(data["exact_acc"] * n)
    require(abs(data["exact_acc"] - hits / n) <= .00005, "LAMBADA accuracy disagrees with hits")
    ppl = data["word_ppl"]
    display = f"{ppl/1000:.1f}k" if stage and ppl > 5000 else f"{ppl:,.0f}"
    return f"{100 * hits / n:.{1 if stage else 2}f}%{footnote} ({display})"


def stage3(models, rope):
    for tag, label in [
        ("nexus7_s42", "AnchorKDA (s42)"), ("nexus7_s137", "AnchorKDA (s137)"),
        ("kimi_kda_s42", "Kimi-KDA (s42, ref)"), ("kimi_kda_s137", "Kimi-KDA (s137)"),
        ("qwen_gdn_s42", "Qwen-GDN (s42)"), ("transformer_s42", "TF++ NoPE"),
        ("anchor_gdn_s42", "AnchorGDN (s42)"),
    ]:
        model = models[tag]
        gold = model["gold_eval"]
        cross = tag == "anchor_gdn_s42"
        ref = models["qwen_gdn_s42"]["gold_eval"] if cross else None
        losses = _losses(gold, model.get("paired_vs_kimi_s42"), reference=ref)
        lam = _lambada(gold["public_benchmarks"]["lambada_openai"], 500, stage=True)
        state = gold["inference_scaling"]["16384"]["state_mb"]
        speed = model["train_tok_per_s"] / 1000
        yield [label, *losses, lam, f"{state:.1f} / {speed:.1f}K" + ("^*" if cross else "")]

    for mode, label in [("native_rope", "TF++ RoPE (Native)"), ("yarn", "TF++ RoPE+YaRN")]:
        losses = _losses(rope["gold_eval_" + mode])
        lam = _lambada(rope["zeroshot"]["lambada_full"], 5153, stage=True, footnote=r"^\ddagger")
        state = rope["gold_eval_native_rope"]["inference_scaling"]["16384"]["state_mb"]
        # The historical L4 training speed is absent from the released JSON.
        yield [label, *losses, lam, f"{state:.1f} / 25.1K^*"]


def scaling(models):
    for tag, scale, name in [
        ("a1_20m_kimi", "20M / Muon", "Kimi-KDA (s42)"),
        ("a2_20m_nexus7", "(300M)", "AnchorKDA (s42)"),
        ("kimi_kda_s42", "68M / Muon", "Kimi-KDA (s42)"),
        ("kimi_kda_s137", "(1.0B)", "Kimi-KDA (s137)"),
        ("nexus7_s42", "", "AnchorKDA (s42)"),
        ("nexus7_s137", "", "AnchorKDA (s137)"),
        ("c1_150m_kimi", "164M / Muon", "Kimi-KDA (s42)"),
        ("c2_150m_nexus7", "(1.5B)", "AnchorKDA (s42)"),
        ("b1_68m_adamw_kimi", "68M / AdamW", "Kimi-KDA (s42)"),
        ("b2_68m_adamw_nexus7", "(80M)", "AnchorKDA (s42)"),
    ]:
        model = models[tag]
        gold = model["gold_eval"]
        pair = model.get("paired_vs_base", model.get("paired_vs_kimi_s42"))
        bench = gold["public_benchmarks"]
        require(bench["hellaswag"]["n_items"] == 500, "Unexpected stage HellaSwag denominator")
        yield [scale, name, *_losses(gold, pair, scaling=True),
               _lambada(bench["lambada_openai"], 500, stage=True),
               f"{100 * bench['hellaswag']['acc_norm']:.1f}%"]


def ablation(models):
    for tag, label in [
        ("01_kimi_lr1x", r"01 Kimi-KDA (1.0\times LR, ref)"),
        ("02_plus_hh", r"02 + \beta\in(0,2) only"),
        ("03_plus_hh_v0", r"03 + \beta\in(0,2) + Gated v_0^\ddagger"),
        ("04_nexus7_clean", "04 AnchorKDA (+ Log-N)"),
        ("08_nexus7_nohh", r"08 AnchorKDA without \beta\in(0,2)"),
        ("05_nexus7_full", "05 AnchorKDA+Nov+x_0"),
        ("06_kimi_lr05x", r"06 Kimi-KDA (0.5\times LR)"),
        ("07_kimi_lr15x", r"07 Kimi-KDA (1.5\times LR, sweep max)"),
    ]:
        model = models[tag]
        gold = model["gold_eval"]
        losses = _losses(gold, model["paired_vs_kimi"], no_pair=tag.startswith("08"))
        acc = gold["state_s3_probe"]["horizons"]["64"]["final_acc"]
        speed = f"{model['train_tok_per_s']/1000:.1f}K"
        yield [label, *losses, f"{100*acc:.1f}%", speed + ("^*" if tag.startswith(("01", "08")) else "")]


def single_doc(data, rope):
    for pair, title in zip(PAIRS, ("68M (s137)", "164M (s42)"), strict=True):
        for dom, domain in (("code", "Code"), ("eng", "English")):
            for role, mode, label in [
                ("kimi", "native", "Kimi (native NoPE)"),
                ("kimi", "ssmax_1.0", "Kimi (fixed Log-N)"),
                ("rope", "yarn_auto", "Transformer++ (RoPE+YaRN, s42)"),
                ("anchor", "native", "Anchor (learned)"),
                ("anchor", "ssmax_1.0", "Anchor (fixed Log-N)"),
            ]:
                if role == "rope":
                    if pair != "68m_s137":
                        continue
                    d = rope["clean_single_doc_16k"][mode][dom]
                    foreign, gain = d["foreign_16k_bpb"], d["real_prefix_gain_bpb"]
                else:
                    d = data["models"][f"{role}_{pair}"][mode][dom]
                    fc = d["foreign_control"]
                    foreign, gain = fc["foreign_mean_bpb"], fc["real_prefix_gain_bpb"]
                n = data["pool_meta"][dom]["n_selected"]
                require(d["n_docs"] == n, f"Document count mismatch for {pair} {role} {dom}")
                group = ""
                if role == "kimi":
                    group = title if mode == "native" else f"{domain} (n={n})"
                vals = [d["by_len"][length]["mean_bpb"] for length in LENGTHS]
                yield [group, label, *(f"{v:.4f}" for v in vals), f"{vals[-1]-vals[0]:+.4f}",
                       f"{foreign:.4f}", f"{gain:+.4f}"]


CHOICES = (("piqa", 1838, "acc_norm"), ("hellaswag_std", 2000, "acc_norm"),
           ("arc_easy", 2376, "acc_norm"), ("winogrande", 1267, "acc"))


def _hits(task, n, metric):
    count = round(task[metric] * n)
    require(task["n"] == n and 0 <= count <= n and abs(task[metric] - count / n) <= 5.01e-6,
            f"Invalid {metric} or denominator for {n} items")
    return count


def _zero_row(scale, name, record, lam):
    wt = record["wikitext103"]
    cells = [f"{100*_hits(record[key], n, metric)/n:.2f}%" for key, n, metric in CHOICES]
    return [scale, name, f"{wt['ppl']:.2f} ({wt['exact_bpb']:.4f})", _lambada(lam, 5153), *cells]


def _exact(name, wins, losses, recorded):
    total = wins + losses
    p = binomtest(wins, total).pvalue if total else 1.
    require(isclose(p, recorded, rel_tol=1e-10), f"Invalid exact McNemar p-value for {name}")
    return p


def _lambada_diff(pair, lam):
    a, b = lam["anchor"]["item_hits"], lam["kimi"]["item_hits"]
    require(len(a) == len(b) == 5153 and set(a + b) <= {0, 1}, f"Invalid LAMBADA vectors for {pair}")
    require(sum(a) == lam["anchor"]["hits"] and sum(b) == lam["kimi"]["hits"],
            f"LAMBADA counts disagree with vectors for {pair}")
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    test = lam["paired_acc_diff"]
    require((wins, losses, wins + losses) == (test["a_only_wins"], test["b_only_wins"], test["discordant"]),
            f"LAMBADA discordances disagree with vectors for {pair}")
    p = _exact(pair, wins, losses, test["mcnemar_p"])
    return f"{100*(wins-losses)/len(a):+.2f} ({p:.1e})"


def _choice_diff(data, key, n, metric):
    test = data["paired_anchor_minus_kimi"][key + "_" + metric]
    wins, losses = test["anchor_only_wins"], test["kimi_only_wins"]
    a, b = (_hits(data[role][key], n, metric) for role in ("anchor", "kimi"))
    require(a - wins == b - losses and 0 <= wins <= a and 0 <= losses <= n-a,
            f"Inconsistent discordances for {key} {metric}")
    p = _exact(key, wins, losses, test["mcnemar_p"])
    delta = 100 * (wins - losses) / n
    require(round(delta, 2) == test["diff_pp"], f"Incorrect paired delta for {key} {metric}")
    return f"{delta:+.2f} ({p:.{4 if p < .01 else 2}f})"


def zeroshot(bench, tier, rope):
    require(tier["n_items"] == 5153, "Unexpected full LAMBADA sample size")
    base = rope["zeroshot"]
    yield _zero_row("68M", "TF++ RoPE (s42)", base, base["lambada_full"])
    for pair in PAIRS:
        data, lam = bench["pairs"][pair], tier["pairs"][pair]
        small = pair == "68m_s137"
        for role, name in [("kimi", "Kimi-KDA"), ("anchor", "AnchorKDA")]:
            require(data[role]["sha256"] == lam[role + "_sha256"], f"Checkpoint mismatch for {pair} {role}")
            scale = "" if small else ("164M" if role == "kimi" else "(s42)")
            yield _zero_row(scale, name + (" (s137)" if small else ""), data[role], lam[role])
        wt = data["paired_anchor_minus_kimi"]["wikitext103_bpb"]
        ratio = data["anchor"]["wikitext103"]["ppl"] / data["kimi"]["wikitext103"]["ppl"]
        require(round(ratio, 4) == wt["ppl_ratio"], f"WikiText ratio mismatch for {pair}")
        for key, n, metric in CHOICES:
            if metric == "acc_norm" and key + "_acc" in data["paired_anchor_minus_kimi"]:
                _choice_diff(data, key, n, "acc")
        yield ["", r"\Delta_A-K (p)", f"{(ratio-1)*100:+.2f}% ({wt['mean_diff']:+.4f})",
               _lambada_diff(pair, lam), *(_choice_diff(data, *spec) for spec in CHOICES)]


def swla(data):
    for pair in PAIRS:
        scale, seed = pair.upper().split("_S")
        for role, name, native in (("kimi", "Kimi-KDA", "NoPE"), ("anchor", "AnchorKDA", "learned Log-N")):
            model = data["models"][f"{role}_{pair}"]["conditions"]
            for mode in ("native", "fixed_logn", "swla_only", "swla_fixed_logn"):
                label = {"native": f"{scale} {name}", "fixed_logn": f"(s{seed})"}.get(mode, "")
                row = [label, mode if mode != "native" else f"native ({native})"]
                for length in LENGTHS:
                    c = model[mode][length]
                    require(c["n_cases"] == 90, f"Unexpected NIAH denominator for {name} {length}")
                    row.append(f"{100*c['exact_acc']:.1f}% ({c['target_nll']:.2f})")
                yield row


def main_scores(main, convex):
    labels = ["Baseline KDA", "Detached dynamic (stopgrad)", r"Static signed (\tanh(b))",
              "RWKV-7 Convex [0,1] (C01--C03)", "Non-negative half_tanh", r"Signed dynamic (\tanh)"]
    tags = [("B01", "B03", "B05"), ("D01", "D02", "D03"), ("B07", "B08", "B09"),
            ("C01", "C02", "C03"), ("T01", "T02", "T03"), ("B02", "B04", "B06")]
    base = main["baseline"]["mean_3seed"]
    signed = main["signed"]["mean_3seed"]
    for arm, label, expected_tags in zip(ARMS, labels, tags, strict=True):
        if arm == "convex":
            rows = [convex["seeds"][seed]["hold200"] for seed in SEEDS]
            prefix = "full_"
            expected = convex["three_seed_mean"]["full_mean"]
        else:
            rows = [main[arm]["seeds"][seed] for seed in SEEDS]
            prefix = ""
            expected = main[arm]["mean_3seed"]
        source = convex if arm == "convex" else main[arm]
        require(tuple(source["seeds"][s]["tag"] for s in SEEDS) == expected_tags, f"Wrong run IDs for {arm}")
        vals = [r[prefix + "mean"] for r in rows]
        for r, value in zip(rows, vals):
            require(isclose(value, (r[prefix + "code"] + r[prefix + "eng"]) / 2),
                    f"Incorrect domain mean for {arm}")
        avg = mean(vals)
        require(isclose(avg, expected), f"Incorrect 3-seed mean for {arm}")
        delta = "---" if arm == "baseline" else f"{avg-base:+.5f}"
        share = {"baseline": "0%", "signed": "100%"}.get(arm, f"{100*(avg-base)/(signed-base):.1f}%")
        yield [label, *(f"{v:.5f}" for v in vals), f"{avg:.5f}", delta, share]


def switches(data):
    for mode, name in (("off", "Block it (from Signed)"), ("on", "Restore full (from Detached)"),
                       ("direction", "Restore direction, keep ordinary norm"),
                       ("strength", "Restore norm, keep ordinary direction")):
        tags = ("B02", "B04") if mode == "off" else ("D01", "D02")
        yield [name, *(f"{data[f'switch_{step}_{mode}_{tag}']['primary']:+.6f}"
                       for step in (1220, 5950) for tag in tags)]


def factorial(data, main):
    for arm, label in (("base", "Baseline (B01,B03,B05)"), ("logn", "Log-N only (B13--B15)"),
                       ("signed", "Signed v_0 only (B02,B04,B06)"),
                       ("signed_logn", "Signed v_0 + Log-N (B16--B18)")):
        hold = data["hold200"][arm]
        # Aggregate full precision, including the legacy mask column.
        full, legacy = (mean(data["seeds"][seed]["hold200"][arm][metric] for seed in SEEDS)
                        for metric in ("full_mean", "clean_mean"))
        require(round(full, 6) == hold["full_mean"] and round(legacy, 6) == hold["clean_mean"],
                f"Factorial {arm} differs from seed means")
        if arm in ("base", "signed"):
            other = main["baseline" if arm == "base" else arm]["mean_3seed"]
            require(isclose(full, other), f"Factorial {arm} differs from main study")
        docs = data["clean_single_doc_16k"][arm]
        yield [label, f"{full:.5f}", f"{legacy:.5f}",
               *(f"{docs[mode][dom]['by_len']['16384']:.4f}"
                 for dom in ("code", "eng") for mode in ("native", "ssmax_1.0"))]


def mechanism(data, convex):
    names = ("Baseline KDA", "Detached", r"Static (\tanh b)", "RWKV-7 Convex", "half_tanh", r"Signed (\tanh)")
    for arm, label in zip(ARMS, names, strict=True):
        m = (convex["three_seed_mean"]["v0_mechanism"] if arm == "convex"
             else data["arms"][arm]["mean_3seed"])
        d = m["deeper_mean"]
        vs_base = "---" if arm == "convex" else f"{m['v0_cos_vs_baseline']:.4f}"
        yield [label, f"{m['v0_rms']:.4f}", f"{m['v0_eff_rank']:.2f}", f"{m['v0_token_cos']:.4f}",
               vs_base, f"{d['raw_v0_cos']:+.4f}", f"{d['mixed_v0_cos']:+.4f}",
               f"{d['cross_term']:+.4f}", f"{d['energy_ratio']:.3f}", f"{d['gate_rawcos_corr']:+.4f}"]


def decode(data):
    for scale, seed in (("68M", "s137"), ("164M", "s42")):
        for role, name in (("kimi", "Kimi-KDA"), ("anchor", "AnchorKDA")):
            model = data["pairs"][f"{scale} ({seed})"][role]
            batch = model["by_batch"]
            for mode in ("eager", "fused_0byte", "fused_absorbed"):
                group = {"eager": f"{scale} {name}",
                         "fused_0byte": f"({seed}, {model['sha256_prefix'][:8]})"}.get(mode, "")
                speeds = [f"{batch[b][length][mode]['median_tok_per_s']:,.1f}"
                          for b, lengths in (("1", ("1024", "16384")), ("16", LENGTHS)) for length in lengths]
                last = batch["16"]["16384"][mode]
                err = "---"
                if mode != "eager":
                    diff = model["parity_fp32"][mode]["max_abs_logit_diff_fp32"]
                    mantissa, exp = f"{diff:.2e}".split("e")
                    err = mantissa + r"\times 10^" + str(int(exp)) if diff else "0.00"
                yield [group, mode, *speeds, f"{last['state_mib']:,.1f}", f"{last['peak_cuda_mib']:,.1f}", err]
