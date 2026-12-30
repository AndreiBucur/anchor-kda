"""Mutation tests for the paper's released-summary verifier."""
import re

import pytest

from paper import verify_tables as audit


@pytest.fixture(scope="module")
def tex():
    return (audit.REPO / "paper/anchor_kda.tex").read_text(encoding="utf-8")


def test_published_tables(tex):
    audit.verify_paper(tex)


@pytest.mark.parametrize(("scope", "before", "after", "message"), [
    # Four single edits used in the public-release audit. Other occurrences
    # remain unchanged, so finding an expected string elsewhere cannot pass.
    ("abstract", "1.01281", "1.01156", "Abstract"),
    ("cont200", "0.77296", "0.79121", "cont200 row"),
    ("needles", "-2.371", "+2.371", "needles row"),
    ("abstract", r"1.53\%", r"9.53\%", "Abstract"),
    ("context", "+0.01704", "-0.01704", "context row"),
    ("needles", "+2.825", "-2.825", "needles row"),
    ("repetition", "+145", "+144", "repetition row"),
    ("decode_l4", "963.17", "969.17", "decode_l4 row"),
    ("stage3", "0.5730", "9.5730", "stage3 row 1"),
    ("zeroshot", r"49.72\%", r"99.72\%", "zeroshot row 1"),
    ("a1_a3", "0.5459", "9.5459", "Tier A"),
    ("scaling", "0.5730", "0.5872", "scaling row"),
    ("ablation", "0.9195", "0.9316", "ablation row"),
    ("clean_single_doc", "+0.3013", "-0.3013", "clean_single_doc row"),
    ("a2_a4", "+0.6283", "-0.6283", "Tier A"),
    ("slopes", "-0.0198", "-0.0197", "Tier A"),
    ("zeroshot", r"57.51\%", r"34.75\%", "zeroshot row 1"),
    ("zeroshot", "0.0048", "0.0014", "zeroshot row 4"),
    ("swla_niah", "5.21", "7.65", "swla_niah row"),
    ("cont200", "0.99609", "1.01156", "cont200 row"),
    ("cont200", "Seed 137", "Seed 42", "cont200 column headings"),
    ("switches", "+0.002792", "-0.002792", "switches row"),
    ("factorial2x2", "1.01156", "1.01157", "factorial2x2 row"),
    ("v0_mech_200m", "-0.1553", "+0.1553", "v0_mech_200m row"),
    ("decode", "2{,}830.4", "2{,}880.5", "decode row"),
])
def test_local_edit_fails(tex, scope, before, after, message):
    if scope == "abstract":
        start = tex.index(r"\begin{abstract}")
        end = tex.index(r"\end{abstract}", start)
    else:
        start = tex.index(r"\label{tab:" + scope + "}")
        end = tex.index(r"\end{table}", start)
    assert before in tex[start:end]
    edited = tex[:start] + tex[start:end].replace(before, after, 1) + tex[end:]
    with pytest.raises(ValueError, match=message):
        audit.verify_paper(edited + "\n% " + before)


def test_swapped_labels_and_duplicate_tables_fail(tex):
    def swapped(match):
        return "HS (2K)" if match[0] == "PIQA" else "PIQA"

    start = tex.index(r"\label{tab:zeroshot}")
    end = tex.index(r"\midrule", start)
    edited = tex[:start] + re.sub(r"PIQA|HS \(2K\)", swapped, tex[start:end]) + tex[end:]
    with pytest.raises(ValueError, match="zeroshot column headings"):
        audit.verify_paper(edited)
    table = tex[tex.rindex(r"\begin{table}", 0, start):tex.index(r"\end{table}", end)]
    with pytest.raises(ValueError, match="Duplicate table"):
        audit.verify_paper(tex + table + r"\end{table}")


def test_bad_denominator_and_exact_p_are_rejected():
    bench = audit._load("paper/zeroshot_eval.json")
    tier = audit._load("paper/tier_a_results.json")["a6_lambada"]
    rope = audit._load("paper/rope_tf_1b.json")
    record = bench["pairs"]["68m_s137"]
    record["anchor"]["winogrande"]["n"] += 1
    with pytest.raises(ValueError, match="denominator"):
        list(audit.rows.zeroshot(bench, tier, rope))
    record["anchor"]["winogrande"]["n"] -= 1
    record["paired_anchor_minus_kimi"]["piqa_acc_norm"]["mcnemar_p"] += .000001
    with pytest.raises(ValueError, match="McNemar"):
        list(audit.rows.zeroshot(bench, tier, rope))


@pytest.mark.parametrize(("before", "after", "where"), [
    (r"1.56\%", r"1.53\%", "Abstract"),
    ("0.01368", "0.01568", "Main 200M results"),
    ("0.01670", "0.01770", "Overlap sensitivity"),
    ("0.01672", "0.01762", "Main 200M results"),
    ("0.00085", "0.00086", "Late trajectory"),
    ("-0.00534", "-0.00354", "Training trajectory"),
    (r"91.84\%", r"91.48\%", "Learning rate schedule"),
    ("-0.015275", "+0.015275", "Main 200M results"),
    (r"1.563\%", r"1.557\%", "Overlap sensitivity"),
    ("-0.011412,+0.003923", "-0.003923,+0.011412", "Factorial contrasts"),
    ("-0.015184,-0.000689", "+0.000689,+0.015184", "Factorial contrasts"),
    ("-0.03434", "-0.01545", "Factorial contrasts"),
    ("0.00131", "0.00231", "Gradient switch interpretation"),
    ("-0.0485,-0.0214", "-0.0214,-0.0485", "16K context prose"),
    ("+0.00180,-0.00242", "-0.00180,+0.00242", "4K prefix replacement limits"),
    ("1.83 nats", "1.93 nats", "16K retrieval prose"),
    ("r=-0.964", "r=-0.954", "Effective rank correlations"),
    ("3.42 and 3.57", "3.42 and 3.67", "LAMBADA repetition prose"),
    ("52.7 MiB", "52.6 MiB", "L4 timing and memory prose"),
    ("95.4\\%", "94.4\\%", "L4 numerical agreement prose"),
])
def test_reported_contrast_direction(tex, before, after, where):
    assert before in tex
    with pytest.raises(ValueError, match=where):
        audit.verify_paper(tex.replace(before, after, 1))
