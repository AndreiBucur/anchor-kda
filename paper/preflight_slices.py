"""Exploratory item slices and matched context contrasts from existing Tier A arrays."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import tiktoken

HERE = Path(__file__).parent


def interval(x):
    """Mean and percentile bootstrap over paired differences."""
    rng = np.random.default_rng(2026)
    boot = np.concatenate([x[rng.integers(len(x), size=(100, len(x)))].mean(1) for _ in range(100)])
    lo, hi = np.percentile(boot, (2.5, 97.5))
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi))


def repeat_effect(pair, groups):
    """Interaction in accuracy gains, resampling items within each stratum."""
    rng = np.random.default_rng(2026)
    d = 100 * np.subtract(pair["anchor"]["item_hits"], pair["kimi"]["item_hits"])
    a, b = d[groups["repeated"]], d[groups["unseen"]]
    def draw(x):
        return x[rng.integers(len(x), size=(100, len(x)))].mean(1)
    boot = np.concatenate([draw(a)-draw(b) for _ in range(100)])
    lo, hi = np.percentile(boot, (2.5, 97.5))
    return dict(mean=float(a.mean()-b.mean()), lo=float(lo), hi=float(hi))


def word_groups(items, enc):
    labels = []
    for item in items:
        context, word = item.strip().rsplit(" ", 1)
        ctx = enc.encode_ordinary(context)
        seq = enc.encode_ordinary(item.strip())
        assert len(seq) <= 1024 and seq[:len(ctx)] == ctx
        repeated = re.search(r"(?<!\w)" + re.escape(word.casefold()) + r"(?!\w)", context.casefold()) is not None
        labels.append([repeated, word[0].isupper(), len(seq)-len(ctx) > 1])
    seen, capital, multi = np.array(labels).T
    return dict(all_items=np.ones(len(seen), dtype=bool), repeated=seen, unseen=~seen,
                repeated_capital=seen & capital, repeated_other=seen & ~capital,
                repeated_single=seen & ~multi, unseen_single=~seen & ~multi)


def word_slices(pair, groups):
    a, b = pair["anchor"], pair["kimi"]
    delta = np.subtract(a["item_hits"], b["item_hits"])
    nll = np.subtract(a["item_nll"], b["item_nll"])
    return {name: dict(n=int(mask.sum()), net_hits=int(delta[mask].sum()),
                       anchor_hits=int(np.sum(np.array(a["item_hits"])[mask])),
                       kimi_hits=int(np.sum(np.array(b["item_hits"])[mask])),
                       acc_pp=interval(100*delta[mask]), nll=interval(nll[mask]))
            for name, mask in groups.items()}


def same_word_contrast(items, groups, pair):
    """Compare mean item gains for the same answer when present vs absent."""
    by_word = {}
    for i, text in enumerate(items):
        key = text.strip().rsplit(" ", 1)[1].casefold()
        by_word.setdefault(key, ([], []))[int(groups["repeated"][i])].append(i)
    common = [(a, b) for a, b in by_word.values() if a and b]
    result = {"words": len(common), "items": sum(len(a)+len(b) for a,b in common)}
    for metric, scale in (("item_hits", 100), ("item_nll", 1)):
        d = scale * np.subtract(pair["anchor"][metric], pair["kimi"][metric])
        values = np.array([d[b].mean() - d[a].mean() for a,b in common])
        result[metric] = interval(values)
    return result


def exposed_targets(tokens, eot, short=1024, targets=512):
    """Count scored tokens with same-document history outside the short input."""
    ids = np.asarray(tokens)
    if not 0 < targets <= short < len(ids) - 1:
        raise ValueError("Expected a nonempty prefix before the short input")
    # A boundary immediately before the short window also excludes extra history.
    start = len(ids) - 1 - short
    boundary = np.maximum.accumulate(ids[start - 1:] == eot)
    return int(np.count_nonzero(~boundary[-targets:]))


def context(data, key, dom, spans, eot):
    pair = data["a1_a3"]["pairs"][key]
    anchor = data["a2_a4_a5"]["models"]["anchor_" + key]["slope_controls"][dom]
    kimi = pair["a3_inference_time_scaling_on_kimi"][dom]["ssmax_1.0"]
    def arr(record):
        return np.array(record["per_span_bpb"])
    k = arr(kimi["16384"]) - arr(kimi["1024"])
    a = arr(anchor["16384"]["ssmax_1.0"]) - arr(anchor["1024"]["ssmax_1.0"])
    preserve = arr(anchor["16384"]["extrap_one"]) - arr(anchor["1024"]["normal"])
    # Does the long input include any extra text from the current document?
    # A boundary exactly before the short input also precludes such text.
    exposure = [exposed_targets(sp["tokens"], eot) for sp in spans]
    no_extra = np.array(exposure) == 0
    by_exposure = {}
    for label, ix in (("none", no_extra), ("some", ~no_extra)):
        if ix.any():
            by_exposure[label] = dict(n=int(ix.sum()), anchor_change=float(a[ix].mean()),
                                      kimi_change=float(k[ix].mean()), did=float((a-k)[ix].mean()))
    gap = arr(anchor["16384"]["ssmax_1.0"]) - arr(kimi["16384"])
    return dict(by_exposure=by_exposure, n=len(spans), n_single_doc=sum(eot not in sp["tokens"] for sp in spans),
                fixed_gap_sample_sd=float(gap.std(ddof=1)),
                approximate_mde_128_iid=float(2.8 * gap.std(ddof=1) / np.sqrt(128)),
                n_spans_with_extra_same_doc=sum(x > 0 for x in exposure),
                n_targets_with_extra_same_doc=exposure, kimi_change=interval(k), anchor_change=interval(a),
                common_fixed_difference_in_differences=interval(a-k),
                preserve_difference_in_differences=interval(preserve-k),
                leave_one_out_fixed_gap=[float(np.delete(gap, i).mean()) for i in range(len(k))])


def main():
    data = json.loads((HERE / "tier_a_results.json").read_text())
    def cached(name):
        p = HERE.parent / "rung1" / "cache" / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == data[name + "_sha256"]
        return json.loads(p.read_text())
    items, spans = cached("tier_a_lambada.json"), cached("tier_a_holdout.json")
    enc = tiktoken.get_encoding("gpt2")
    groups = word_groups(items, enc)
    out = {}
    for key, pair in data["a6_lambada"]["pairs"].items():
        slices = word_slices(pair, groups)
        contrast = same_word_contrast(items, groups, pair)
        out[key] = {"lambada": slices, "same_word": contrast,
                    "repeated_minus_unseen_pp": repeat_effect(pair, groups)}
        print(key, "same word", contrast)
        for name, r in slices.items():
            print(key, name, r["n"], r["net_hits"], *[round(x,3) for x in r["acc_pp"].values()], round(r["nll"]["mean"],3))
        for dom in ("code", "eng"):
            result = context(data, key, dom, spans[dom + "_spans"][:10], enc.eot_token)
            out[key][dom] = result
            print(dom, result["n_single_doc"], result["n_targets_with_extra_same_doc"],
                  result["common_fixed_difference_in_differences"],result["preserve_difference_in_differences"])
    (HERE / "preflight_slices.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
