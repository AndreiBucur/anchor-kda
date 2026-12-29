"""Independently derive the four Paper 1 revision tables from versioned result JSONs.

Each function recomputes its cells from raw per-span, per-item, or per-trial records,
cross-checks the stored summaries, and returns ``list[list[str]]`` rows compatible with
``paper.verify_tables._ordered`` and ``paper.verify_tables._cell``.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean, median

PAPER = Path(__file__).resolve().parent

SEEDS_200M: tuple[tuple[int, str, str], ...] = (
    (42, "B01", "B02"),
    (137, "B03", "B04"),
    (2026, "B05", "B06"),
)
PAIRS_STAGE: tuple[tuple[str, str], ...] = (
    ("68m_s137", "68M"),
    ("164m_s42", "164M"),
)
DECODE_PAIRS: tuple[tuple[str, str], ...] = (
    ("68M (s137)", "68M"),
    ("164M (s42)", "164M"),
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _load_json(source: dict | str | Path | None, filename: str) -> dict:
    if source is None:
        return json.loads((PAPER / filename).read_text(encoding="utf-8"))
    if isinstance(source, (str, Path)):
        return json.loads(Path(source).read_text(encoding="utf-8"))
    if isinstance(source, dict):
        return source
    raise TypeError(f"Expected dict, path, or None for {filename}, got {type(source).__name__}")


def _check_vector(vec: object, expected_len: int, label: str) -> list[float]:
    require(isinstance(vec, list) and len(vec) == expected_len, f"{label}: expected list of length {expected_len}")
    require(all(_is_finite(x) for x in vec), f"{label}: non-finite entry")
    return [float(x) for x in vec]


def _check_binary(vec: object, expected_len: int, label: str) -> list[int]:
    require(isinstance(vec, list) and len(vec) == expected_len, f"{label}: expected list of length {expected_len}")
    require(all(_is_int(x) and x in (0, 1) for x in vec), f"{label}: expected binary 0/1 integers")
    return list(vec)


def context(data: dict | str | Path | None = None) -> list[list[str]]:
    """Derive 200M B01-B06 fixed-Log-N (ssmax_1.0) 16K context decomposition rows.

    Columns: domain, n_docs, signed-base 1K, delta(foreign-1K), delta(real-foreign), delta16K.
    """
    payload = _load_json(data, "clean_validation_16k.json")
    models = payload["models"]
    meta = payload.get("meta")
    contrasts = payload.get("contrasts", {}).get("200m_3seed_signed_minus_base", {}).get("ssmax_1.0")

    rows: list[list[str]] = []
    for dom, domain_label in (("code", "Python"), ("eng", "English")):
        first_sec = models[SEEDS_200M[0][1]]["ssmax_1.0"][dom]
        n_docs = first_sec["n_docs"]
        require(_is_int(n_docs) and n_docs > 0, f"Invalid n_docs for {dom}: {n_docs!r}")
        if meta is not None and f"n_{dom}_docs" in meta:
            require(meta[f"n_{dom}_docs"] == n_docs, f"Meta document count mismatch for {dom}")

        ref_target_bytes = first_sec["target_bytes"]
        ref_donors = first_sec["foreign_control"]["donor_indices"]

        baseline = []
        seed_d1k: list[float] = []
        seed_dfgn_1k: list[float] = []
        seed_dreal_fgn: list[float] = []
        seed_d16k: list[float] = []

        for seed, base_tag, signed_tag in SEEDS_200M:
            vecs: dict[str, tuple[list[float], list[float], list[float]]] = {}
            for tag, variant in ((base_tag, "base"), (signed_tag, "signed")):
                rec = models[tag]
                require(rec["tag"] == tag and rec["variant"] == variant and rec["seed"] == seed,
                        f"Unexpected model metadata for {tag}")
                sec = rec["ssmax_1.0"][dom]
                require(sec["n_docs"] == n_docs, f"Document count mismatch for {tag} {dom}")
                require(sec["target_bytes"] == ref_target_bytes, f"target_bytes mismatch for {tag} {dom}")
                fc = sec["foreign_control"]
                require(fc["ctx_len"] == 16384 and fc["short_ctx_len"] == 1024,
                        f"Unexpected foreign_control context lengths for {tag} {dom}")
                require(fc["donor_indices"] == ref_donors, f"donor_indices mismatch for {tag} {dom}")

                v1k = _check_vector(sec["by_len"]["1024"]["per_span_bpb"], n_docs, f"{tag} {dom} 1024")
                v16k = _check_vector(sec["by_len"]["16384"]["per_span_bpb"], n_docs, f"{tag} {dom} 16384")
                vfgn = _check_vector(fc["per_span_foreign_bpb"], n_docs, f"{tag} {dom} foreign")
                vdonors = fc["per_span_donor_bpb"]
                require(isinstance(vdonors, list) and len(vdonors) == n_docs,
                        f"{tag} {dom} per_span_donor_bpb length mismatch")
                for idx, (donor_row, fgn_val) in enumerate(zip(vdonors, vfgn, strict=True)):
                    require(isinstance(donor_row, list) and len(donor_row) > 0
                            and all(_is_finite(x) for x in donor_row),
                            f"{tag} {dom} donor row {idx} invalid")
                    require(abs(fmean(donor_row) - fgn_val) <= 1e-5,
                            f"{tag} {dom} doc {idx}: per_span_foreign_bpb disagrees with donor mean")

                m1k, m16k, mfgn = fmean(v1k), fmean(v16k), fmean(vfgn)
                require(abs(m1k - sec["by_len"]["1024"]["mean_bpb"]) <= 1e-5,
                        f"{tag} {dom} 1K mean_bpb mismatch")
                require(abs(m16k - sec["by_len"]["16384"]["mean_bpb"]) <= 1e-5,
                        f"{tag} {dom} 16K mean_bpb mismatch")
                require(abs(mfgn - fc["foreign_mean_bpb"]) <= 1e-5,
                        f"{tag} {dom} foreign_mean_bpb mismatch")
                require(abs(m1k - fc["short_mean_bpb"]) <= 1e-5,
                        f"{tag} {dom} short_mean_bpb mismatch")
                require(abs(m16k - fc["real_mean_bpb"]) <= 1e-5,
                        f"{tag} {dom} real_mean_bpb mismatch")
                require(abs((mfgn - m16k) - fc["real_prefix_gain_bpb"]) <= 1e-5,
                        f"{tag} {dom} real_prefix_gain_bpb mismatch")
                require(abs((m16k - m1k) - fc["real_minus_short_bpb"]) <= 1e-5,
                        f"{tag} {dom} real_minus_short_bpb mismatch")
                require(abs((mfgn - m1k) - fc["foreign_minus_short_bpb"]) <= 1e-5,
                        f"{tag} {dom} foreign_minus_short_bpb mismatch")
                vecs[variant] = (v1k, vfgn, v16k)

            b1k, bfgn, b16k = vecs["base"]
            s1k, sfgn, s16k = vecs["signed"]
            baseline.append([fmean(b1k), fmean(bfgn)-fmean(b1k),
                             fmean(b16k)-fmean(bfgn), fmean(b16k)])
            seed_d1k.append(fmean(s - b for s, b in zip(s1k, b1k, strict=True)))
            seed_dfgn_1k.append(fmean((sf - s) - (bf - b) for sf, s, bf, b in zip(sfgn, s1k, bfgn, b1k, strict=True)))
            seed_dreal_fgn.append(fmean((s16 - sf) - (b16 - bf) for s16, sf, b16, bf in zip(s16k, sfgn, b16k, bfgn, strict=True)))
            seed_d16k.append(fmean(s - b for s, b in zip(s16k, b16k, strict=True)))

        d1k = fmean(seed_d1k)
        dfgn_1k = fmean(seed_dfgn_1k)
        dreal_fgn = fmean(seed_dreal_fgn)
        d16k = fmean(seed_d16k)
        require(math.isclose(d1k + dfgn_1k + dreal_fgn, d16k, abs_tol=1e-12),
                f"Context decomposition identity failed for {dom}")

        if contrasts is not None and dom in contrasts:
            cdom = contrasts[dom]
            require(cdom["seed_averaged_1024"]["n_docs"] == n_docs, f"Contrast n_docs mismatch for {dom}")
            require(abs(d1k - cdom["seed_averaged_1024"]["a_minus_b"]) <= 1e-5,
                    f"Contrast 1K mismatch for {dom}")
            require(abs(d16k - cdom["seed_averaged_16384"]["a_minus_b"]) <= 1e-5,
                    f"Contrast 16K mismatch for {dom}")
            require(abs((d1k + dfgn_1k) - cdom["seed_averaged_foreign_16k"]["a_minus_b"]) <= 1e-5,
                    f"Contrast foreign 16K mismatch for {dom}")
            require(abs((dfgn_1k + dreal_fgn) - cdom["seed_averaged_real_minus_short_16k"]["a_minus_b"]) <= 1e-5,
                    f"Contrast real-short 16K mismatch for {dom}")

        short, penalty, restoration, real = map(fmean, zip(*baseline, strict=True))
        rows.append([domain_label + ", Baseline", str(n_docs), f"{short:.5f}",
                     f"{penalty:+.5f}", f"{restoration:+.5f}", f"{real:.5f}"])
        rows.append([
            domain_label + r", \Delta",
            f"{n_docs:d}",
            f"{d1k:+.5f}",
            f"{dfgn_1k:+.5f}",
            f"{dreal_fgn:+.5f}",
            f"{d16k:+.5f}",
        ])
    return rows


def lambada_groups(cache: Path) -> dict:
    """Rebuild the text-free masks from the original ordered LAMBADA cache."""
    raw = cache.read_bytes()
    unseen, multiline, duplicates = [], [], []
    seen = set()
    for i, passage in enumerate(json.loads(raw)):
        context, word = passage.strip().rsplit(" ", 1)
        if not re.search(r"(?<!\w)" + re.escape(word.casefold()) + r"(?!\w)", context.casefold()):
            unseen.append(i)
        if "\n" in word:
            multiline.append(i)
        if passage in seen:
            duplicates.append(i)
        seen.add(passage)
    return dict(cache_sha256=hashlib.sha256(raw).hexdigest(), unseen=unseen,
                multiline=multiline, duplicates=duplicates)


def repetition(
    slices: dict | str | Path | None = None,
    tier: dict | str | Path | None = None,
) -> list[list[str]]:
    """Derive LAMBADA repeated-vs-unseen hit breakdown, cross-checked with Tier A totals.

    Columns: scale, baseline hits, anchor hits, repeated net hits, unseen net hits, overall net hits.
    """
    slice_data = _load_json(slices, "preflight_slices.json")
    tier_data = _load_json(tier, "tier_a_results.json")
    lam_tier = tier_data["a6_lambada"] if "a6_lambada" in tier_data else tier_data
    masks = _load_json(None, "lambada_groups.json")
    if "tier_a_lambada.json_sha256" in tier_data:
        require(masks["cache_sha256"] == tier_data["tier_a_lambada.json_sha256"], "LAMBADA split mismatch")
    cache = PAPER.parent / "rung1" / "cache" / "tier_a_lambada.json"
    if cache.is_file():
        require(lambada_groups(cache) == masks, "LAMBADA masks disagree with the original split")
    unseen = set(masks["unseen"])
    flagged = set(masks["multiline"] + masks["duplicates"])
    require(len(unseen) == 918 and len(masks["multiline"]) == 7 and len(masks["duplicates"]) == 2
            and len(flagged) == 9 and (unseen | flagged) <= set(range(5153)), "Invalid LAMBADA masks")
    expected_n = lam_tier["n_items"]
    require(_is_int(expected_n) and expected_n == 5153, f"Unexpected LAMBADA n_items: {expected_n!r}")

    rows: list[list[str]] = []
    for pair_key, scale_label in PAIRS_STAGE:
        lam = slice_data[pair_key]["lambada"]
        all_s, rep_s, uns_s = lam["all_items"], lam["repeated"], lam["unseen"]

        for name, sl in (("all_items", all_s), ("repeated", rep_s), ("unseen", uns_s)):
            for field in ("n", "kimi_hits", "anchor_hits", "net_hits"):
                require(_is_int(sl[field]), f"{pair_key} {name} {field} is not an integer")
            require(0 <= sl["kimi_hits"] <= sl["n"] and 0 <= sl["anchor_hits"] <= sl["n"],
                    f"{pair_key} {name} hit count out of range")
            require(sl["anchor_hits"] - sl["kimi_hits"] == sl["net_hits"],
                    f"{pair_key} {name} net_hits disagrees with anchor - kimi")

        require(all_s["n"] == expected_n and rep_s["n"] + uns_s["n"] == all_s["n"],
                f"{pair_key} repeated + unseen n mismatch")
        require(rep_s["kimi_hits"] + uns_s["kimi_hits"] == all_s["kimi_hits"],
                f"{pair_key} repeated + unseen baseline hits mismatch")
        require(rep_s["anchor_hits"] + uns_s["anchor_hits"] == all_s["anchor_hits"],
                f"{pair_key} repeated + unseen anchor hits mismatch")
        require(rep_s["net_hits"] + uns_s["net_hits"] == all_s["net_hits"],
                f"{pair_key} repeated + unseen net hits mismatch")

        t_pair = lam_tier["pairs"][pair_key]
        k_vec = _check_binary(t_pair["kimi"]["item_hits"], expected_n, f"{pair_key} tier_a kimi item_hits")
        a_vec = _check_binary(t_pair["anchor"]["item_hits"], expected_n, f"{pair_key} tier_a anchor item_hits")
        for key, hits in (("kimi_hits", k_vec), ("anchor_hits", a_vec)):
            require(uns_s["n"] == len(unseen) and sum(hits[i] for i in unseen) == uns_s[key],
                    f"{pair_key} {key} on unseen items disagrees with mask")
        require(all(k_vec[i] == a_vec[i] for i in flagged), f"{pair_key} flagged items change hit gain")
        k_total = sum(k_vec)
        a_total = sum(a_vec)
        require(k_total == t_pair["kimi"]["hits"] == all_s["kimi_hits"],
                f"{pair_key} baseline hits disagree between preflight_slices and tier_a")
        require(a_total == t_pair["anchor"]["hits"] == all_s["anchor_hits"],
                f"{pair_key} anchor hits disagree between preflight_slices and tier_a")
        require(a_total - k_total == all_s["net_hits"],
                f"{pair_key} overall net hits disagree with tier_a totals")
        if "paired_acc_diff" in t_pair:
            wins = sum(a > k for a, k in zip(a_vec, k_vec, strict=True))
            losses = sum(a < k for a, k in zip(a_vec, k_vec, strict=True))
            pad = t_pair["paired_acc_diff"]
            require((wins, losses) == (pad["a_only_wins"], pad["b_only_wins"]),
                    f"{pair_key} tier_a paired discordances disagree with item vectors")
            require(wins - losses == all_s["net_hits"],
                    f"{pair_key} discordant net wins disagree with net_hits")

        rows.append([
            scale_label,
            f"{k_total:d}",
            f"{a_total:d}",
            f"{rep_s['net_hits']:+d}",
            f"{uns_s['net_hits']:+d}",
            f"{all_s['net_hits']:+d}",
        ])
    return rows


def needles(data: dict | str | Path | None = None) -> list[list[str]]:
    """Compare both 16K inference rules against a single ordered prompt panel."""
    payload = _load_json(data, "swla_niah_200m_signed.json")
    return [
        [label, *row]
        for label, condition in (("Fixed", "fixed_logn"), ("Fixed + SWLA", "swla_fixed_logn"))
        for row in _needle_condition(payload, condition)
    ]


def _needle_condition(payload: dict, condition: str) -> list[list[str]]:
    models = payload["models"]
    meta = payload.get("meta")

    first = models[SEEDS_200M[0][1]]["conditions"]["swla_fixed_logn"]["16384"]
    n_cases = first["n_cases"]
    require(_is_int(n_cases) and n_cases > 0, f"Invalid NIAH n_cases: {n_cases!r}")
    if meta is not None and "n_cases" in meta:
        require(meta["n_cases"] == n_cases, "Meta n_cases mismatch")

    ref_prompts = first["prompt_sha256_prefix"]
    require(isinstance(ref_prompts, list) and len(ref_prompts) == n_cases
            and all(isinstance(p, str) and len(p) > 0 for p in ref_prompts),
            "Invalid reference prompt_sha256_prefix list")
    require(len(set(ref_prompts)) == n_cases, "Duplicate prompt IDs in NIAH 16K panel")
    ref_depths = first["item_depths"]
    require(isinstance(ref_depths, list) and len(ref_depths) == n_cases, "Invalid reference item_depths")

    rows: list[list[str]] = []
    base_hits_list: list[int] = []
    signed_hits_list: list[int] = []
    base_nlls_list: list[float] = []
    signed_nlls_list: list[float] = []

    for seed, base_tag, signed_tag in SEEDS_200M:
        mb = models[base_tag]
        ms = models[signed_tag]
        require(mb["tag"] == base_tag and mb["variant"] == "base" and mb["seed"] == seed,
                f"Unexpected metadata for {base_tag}")
        require(ms["tag"] == signed_tag and ms["variant"] == "signed" and ms["seed"] == seed,
                f"Unexpected metadata for {signed_tag}")

        cb = mb["conditions"][condition]["16384"]
        cs = ms["conditions"][condition]["16384"]
        for tag, cond in ((base_tag, cb), (signed_tag, cs)):
            require(cond["n_cases"] == n_cases, f"{tag} n_cases mismatch")
            require(cond["prompt_sha256_prefix"] == ref_prompts,
                    f"{tag} prompt_sha256_prefix differs from reference item order")
            require(cond["item_depths"] == ref_depths, f"{tag} item_depths mismatch")

        b_hits_vec = _check_binary(cb["item_hits"], n_cases, f"{base_tag} item_hits")
        s_hits_vec = _check_binary(cs["item_hits"], n_cases, f"{signed_tag} item_hits")
        b_nll_vec = _check_vector(cb["item_nlls"], n_cases, f"{base_tag} item_nlls")
        s_nll_vec = _check_vector(cs["item_nlls"], n_cases, f"{signed_tag} item_nlls")

        b_hits = sum(b_hits_vec)
        s_hits = sum(s_hits_vec)
        require(b_hits == cb["hits"] and s_hits == cs["hits"], f"Seed {seed} hit sum disagrees with summary")
        require(abs(cb["exact_acc"] - b_hits / n_cases) <= 1e-5, f"{base_tag} exact_acc mismatch")
        require(abs(cs["exact_acc"] - s_hits / n_cases) <= 1e-5, f"{signed_tag} exact_acc mismatch")

        b_nll = fmean(b_nll_vec)
        s_nll = fmean(s_nll_vec)
        d_nll = fmean(s - b for s, b in zip(s_nll_vec, b_nll_vec, strict=True))
        require(abs(b_nll - cb["target_nll"]) <= 1e-5, f"{base_tag} target_nll mismatch")
        require(abs(s_nll - cs["target_nll"]) <= 1e-5, f"{signed_tag} target_nll mismatch")
        require(math.isclose(d_nll, s_nll - b_nll, abs_tol=1e-12), f"Seed {seed} delta NLL identity failed")

        base_hits_list.append(b_hits)
        signed_hits_list.append(s_hits)
        base_nlls_list.append(b_nll)
        signed_nlls_list.append(s_nll)

        rows.append([
            f"{seed:d}",
            f"{b_hits:d}",
            f"{s_hits:d}",
            f"{b_nll:.3f}",
            f"{s_nll:.3f}",
            f"{d_nll:+.3f}",
        ])

    summary = payload.get("summary", {}).get("by_arm")
    if summary is not None:
        sb = summary["base"][condition]["16384"]
        ss = summary["signed"][condition]["16384"]
        require(sb["per_seed_hits"] == base_hits_list and sb["pooled_hits"] == sum(base_hits_list),
                "Base NIAH summary hits disagree with per-seed vectors")
        require(ss["per_seed_hits"] == signed_hits_list and ss["pooled_hits"] == sum(signed_hits_list),
                "Signed NIAH summary hits disagree with per-seed vectors")
        require(abs(fmean(base_nlls_list) - sb["mean_target_nll"]) <= 1e-5,
                "Base NIAH summary mean_target_nll mismatch")
        require(abs(fmean(signed_nlls_list) - ss["mean_target_nll"]) <= 1e-5,
                "Signed NIAH summary mean_target_nll mismatch")

    return rows


def decode_l4(data: dict | str | Path | None = None) -> list[list[str]]:
    """Derive L4 B=16 16K decode throughput, steady-decode peak MiB, and argmax agreement rows.

    Columns: model, eager tok/s, absorbed tok/s, eager peak MiB, absorbed peak MiB, absorbed argmax hits (/128).
    """
    payload = _load_json(data, "decode_bench_cuda_v2.json")
    meta = payload["meta"]
    decode_steps = meta["decode_steps"]
    n_trials = meta["trials"]
    require(_is_int(decode_steps) and decode_steps > 0, f"Invalid decode_steps: {decode_steps!r}")
    require(_is_int(n_trials) and n_trials > 0, f"Invalid trials count: {n_trials!r}")
    require(16 in meta["batch_sizes"] and 16384 in meta["ctx_lens"], "Missing B16 or 16K in decode meta")

    batch_size = 16
    rows: list[list[str]] = []
    for pair_key, scale_label in DECODE_PAIRS:
        pair = payload["pairs"][pair_key]
        for role, role_label in (("kimi", "Kimi"), ("anchor", "Anchor")):
            cell = pair[role]["by_batch"]["16"]["16384"]
            metrics: dict[str, tuple[float, float]] = {}
            for mode in ("eager", "fused_absorbed"):
                entry = cell[mode]
                trials = entry["trials"]
                require(isinstance(trials, list) and len(trials) == n_trials,
                        f"{pair_key} {role} {mode}: expected {n_trials} trials")
                rates: list[float] = []
                peaks_bytes: list[int] = []
                for idx, tr in enumerate(trials):
                    elapsed = tr["elapsed_s"]
                    require(_is_finite(elapsed) and elapsed > 0,
                            f"{pair_key} {role} {mode} trial {idx}: invalid elapsed_s")
                    rates.append(batch_size * decode_steps / float(elapsed))
                    alloc = tr["cuda_peaks"]["steady_decode"]["allocated_bytes"]
                    require(_is_int(alloc) and alloc > 0,
                            f"{pair_key} {role} {mode} trial {idx}: invalid steady_decode allocated_bytes")
                    peaks_bytes.append(alloc)

                med_rate = median(rates)
                peak_mib = max(peaks_bytes) / (1024 * 1024)
                require(abs(med_rate - entry["median_tok_per_s"]) <= 0.01,
                        f"{pair_key} {role} {mode}: median tok/s disagrees with trials")
                if "trials_tok_per_s" in entry:
                    require(len(entry["trials_tok_per_s"]) == n_trials
                            and all(abs(r - rec) <= 0.01 for r, rec in zip(rates, entry["trials_tok_per_s"], strict=True)),
                            f"{pair_key} {role} {mode}: trials_tok_per_s disagrees with elapsed_s")
                require(abs(peak_mib - entry["steady_decode_peak_allocated_cuda_mib"]) <= 0.051,
                        f"{pair_key} {role} {mode}: steady_decode peak MiB disagrees with trials")
                metrics[mode] = (med_rate, peak_mib)

            ev = cell["eager"]["validation_timed_dtype"]
            av = cell["fused_absorbed"]["validation_timed_dtype"]
            require(ev["input_ids"] == av["input_ids"],
                    f"{pair_key} {role}: eager and fused_absorbed validation input_ids differ")
            require(ev["steps"] == av["steps"] == 8 and ev["rows"] == av["rows"] == 128,
                    f"{pair_key} {role}: unexpected validation shape (expected 16x8=128)")
            e_argmax = ev["argmax"]
            a_argmax = av["argmax"]
            require(isinstance(e_argmax, list) and isinstance(a_argmax, list)
                    and len(e_argmax) == len(a_argmax) == batch_size,
                    f"{pair_key} {role}: unexpected validation argmax batch size")

            hits = 0
            total = 0
            for ra, rb in zip(e_argmax, a_argmax, strict=True):
                require(isinstance(ra, list) and isinstance(rb, list) and len(ra) == len(rb) == 8,
                        f"{pair_key} {role}: unexpected validation argmax step length")
                for a, b in zip(ra, rb, strict=True):
                    require(_is_int(a) and _is_int(b), f"{pair_key} {role}: non-integer argmax token id")
                    hits += int(a == b)
                    total += 1
            require(total == 128, f"{pair_key} {role}: expected 128 validation tokens, got {total}")
            require(ev["argmax_matches"] == 128, f"{pair_key} {role}: eager self-match != 128")
            require(hits == av["argmax_matches"],
                    f"{pair_key} {role}: recomputed argmax hits ({hits}) != recorded ({av['argmax_matches']})")

            eager_tok_s, eager_peak_mib = metrics["eager"]
            absorbed_tok_s, absorbed_peak_mib = metrics["fused_absorbed"]
            rows.append([
                f"{scale_label} {role_label}",
                f"{eager_tok_s:.2f}",
                f"{absorbed_tok_s:.2f}",
                f"{eager_peak_mib:.1f}",
                f"{absorbed_peak_mib:.1f}",
                f"{hits:d}",
            ])
    return rows


def main() -> None:
    sections = (
        ("context", context()),
        ("repetition", repetition()),
        ("needles", needles()),
        ("decode_l4", decode_l4()),
    )
    for name, table_rows in sections:
        print(f"=== {name} ===")
        for row in table_rows:
            print("  " + " | ".join(row))


if __name__ == "__main__":
    main()
