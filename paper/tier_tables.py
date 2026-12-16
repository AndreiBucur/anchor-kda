"""Generate the Tier A table bodies from keyed rows. Run with --write to refresh LaTeX."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
KEYS = ("anchor_68m_s137", "anchor_164m_s42", "anchor_gdn_68m_s42")


def render_context(data):
    rows = []
    for key, title in zip(KEYS, (r"68M (s137)", r"164M (s42)")):
        pair = data["a1_a3"]["pairs"][key.removeprefix("anchor_")]
        a2 = data["a2_a4_a5"]["models"][key]["a2_interventions"]
        for dom, domain in (("code", "Code"), ("eng", "English")):
            if rows:
                rows.append(r"\midrule")
            k = pair["kimi_a1"][dom]
            anchor = pair["anchor_a1"][dom]
            modes = pair["a3_inference_time_scaling_on_kimi"][dom]
            fixed = dict(modes["ssmax_1.0"])
            repl = {L: d["ssmax_1.0"] for L, d in a2[dom].items() if "ssmax_1.0" in d}
            did = pair["a1_paired"][dom]["16384"]["did_D_L"]
            labels = [title, domain, "$D_{16K}=" + f"{did['mean_diff']:.4f}$",
                      f"CI $[{did['ci95_lo']:.3f}, {did['ci95_hi']:.3f}]$", ""]
            conditions = [("Kimi-KDA", k), ("Kimi with transplanted slopes", modes["transplant"]),
                          ("Kimi with fixed Log-N", fixed), ("AnchorKDA (learned)", anchor),
                          ("AnchorKDA (fixed replacement)", repl)]
            for label, (name, scores) in zip(labels, conditions):
                cells = [f"${sum(scores[L]['per_span_bpb']) / len(scores[L]['per_span_bpb']):.4f}$" if L in scores else "---"
                         for L in ("1024", "4096", "8192", "16384")]
                delta = sum(a - b for a, b in zip(scores["16384"]["per_span_bpb"],
                                                   k["16384"]["per_span_bpb"], strict=True)) / len(k["16384"]["per_span_bpb"])
                rows.append(" & ".join([label, name, *cells, f"${delta:+.4f}$"]) + r" \\")
    return "\n".join(rows)


def render_interventions(data):
    models = [data["a2_a4_a5"]["models"][key] for key in KEYS]
    code = [model["a2_interventions"]["code"]["8192"] for model in models]
    rows = []

    def wide(label, cells):
        rows.append(label + " & " + " & ".join(r"\multicolumn{2}{c}{$" + value + "$}" for value in cells) + r" \\")

    wide("Unperturbed (bpb)", [f"{c['full']['exact_bpb']:.4f}" for c in code])
    names = {"disable_v0": "Zero gate", "const_mean_v0": "Static mean", "const_rms_v0": "Signed RMS",
             "delay1_v0": "Lag 1", "delay8_v0": "Lag 8", "delay32_v0": "Lag 32",
             "past32_v0": "Sample past 32", "donor_v0": "Donor sequence",
             "disable_logn": "Disable Log-N", "init_logn_0.5": "Uniform slope 0.5",
             "layer_mean_logn": "Layer mean slope", "ssmax_1.0": "Fixed replacement",
             "cap_beta_1.0": r"Cap $\beta$ at 1"}
    for mode, name in names.items():
        row = [name]
        for c in code:
            delta = c[mode]["delta_vs_full_bpb"]
            row.extend([f"${delta['mean_diff']:+.4f}$", f"($t={delta['t_stat']:+.1f}$)"])
        rows.append(" & ".join(row) + r" \\")
    rows.extend([r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Final attention layer, learned scaling $\to$ no scaling}} \\"])
    for metric, label, factor, places in (("mean_entropy", "Entropy (nats)", 1, 3),
                                         ("mean_neff", r"Mean $\exp(H)$", 1, 1),
                                         ("top16_mass", r"Top-16 mass (\%)", 100, 1)):
        cells = []
        for model in models:
            e = model["a4_attention_entropy"]
            li = max(e["full"], key=int)
            cells.append(r" \to ".join(f"{e[mode][li]['8191'][metric]*factor:.{places}f}"
                                       for mode in ("full", "disable_logn")))
        wide(label, cells)
    return "\n".join(rows)


def render_slopes(data):
    rows = []
    for key, title in zip(KEYS, ("68M", "164M")):
        slopes = data["a2_a4_a5"]["models"][key]["slope_controls"]
        for dom, label in (("code", "code"), ("eng", "English")):
            cells = [f"{title} {label}"]
            for mode in ("clip_neg", "neg_one", "random_one", "extrap_one", "ssmax_1.0"):
                delta = slopes[dom]["16384"][mode]["delta_vs_full_bpb"]["mean_diff"]
                cells.append(f"${delta:+.4f}$")
            rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def refresh(tex, data):
    tables = [("a1_a3", render_context), ("a2_a4", render_interventions)]
    tables.append(("slopes", render_slopes))
    for label, render in tables:
        start = tex.index("\n", tex.index(r"\midrule", tex.index(r"\label{tab:" + label + "}"))) + 1
        end = tex.index(r"\bottomrule", start)
        tex = tex[:start] + render(data) + "\n" + tex[end:]
    return tex


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = HERE / "anchor_kda.tex"
    old = path.read_text()
    new = refresh(old, json.loads((HERE / "tier_a_results.json").read_text()))
    if args.write:
        path.write_text(new)
    elif new != old:
        raise SystemExit("Tier A table mismatch. Run paper/tier_tables.py --write")
