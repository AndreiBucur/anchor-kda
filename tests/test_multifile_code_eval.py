"""Unit tests for MultiFile-Dep-16K (0%-overlap held-out Python dependency benchmark)."""

from pathlib import Path

import numpy as np
import tiktoken
import torch

from paper.multifile_code_eval import (
    EOT_ID,
    build_multifile_suite,
    evaluate_multifile_suite,
    load_multifile_suite,
    save_multifile_suite,
)
from rung15.anchor_kda2 import create_anchor_kda2


def _make_synthetic_val_bin(path: Path) -> None:
    enc = tiktoken.get_encoding("gpt2")
    docs = []
    for i in range(10):
        fn = f"compute_metric_{i:02d}"
        code = (
            f"import math\n\n"
            f"def {fn}(values, scale=1.0):\n"
            f"    total = 0.0\n"
            f"    for v in values:\n"
            f"        total += v * scale\n"
            f"    return total / max(len(values), 1)\n\n"
            + "# " + ("padding comment line for realistic module length\n# " * 12) + "\n"
            + f"def run_pipeline_{i:02d}(items):\n"
            f"    cleaned = [float(x) for x in items if x is not None]\n"
            f"    score = {fn}(cleaned, scale=2.0)\n"
            f"    return score\n"
        )
        docs.extend(enc.encode(code))
        docs.append(EOT_ID)
    for j in range(6):
        filler = f"# helper module {j}\n" + ("def util_noop(x):\n    return x + 1\n\n" * 20)
        docs.extend(enc.encode(filler))
        docs.append(EOT_ID)
    np.asarray(docs, dtype=np.uint16).tofile(path)


def test_build_and_evaluate_multifile_suite_cpu(tmp_path):
    val_bin = tmp_path / "val_code.bin"
    train_bin = tmp_path / "train.bin"
    _make_synthetic_val_bin(val_bin)
    np.arange(500, dtype=np.uint16).tofile(train_bin)

    suite = build_multifile_suite(
        val_bin,
        train_bin,
        eval_lens=(256,),
        depths=(0.1, 0.5, 0.9),
        n_cases_per_len=4,
        seed=42,
    )
    assert suite["meta"]["n_clean_defs"] >= 6
    assert len(suite["symbol_cases"]["256"]) == 4
    assert len(suite["patch4_cases"]["256"]) == 4

    # Verify swapped prompt differs ONLY inside the distant definition region (identical caller suffix!)
    c0 = suite["symbol_cases"]["256"][0]
    assert len(c0.prompt_ids) == 256 and len(c0.swapped_prompt_ids) == 256
    assert c0.prompt_ids != c0.swapped_prompt_ids
    assert c0.prompt_ids[-30:] == c0.swapped_prompt_ids[-30:]

    # Verify exact GPT-2 BPE boundary: "score = " merges trailing space into target symbol!
    enc = tiktoken.get_encoding("gpt2")
    decoded_tail = enc.decode(c0.prompt_ids[-8:] + c0.target_ids)
    assert f"score = {c0.func_name}" in decoded_tail
    assert enc.decode(c0.target_ids) == f" {c0.func_name}"

    # Verify JSON save/load round-trip preserves every case bit-for-bit
    json_path = tmp_path / "mf_suite.json"
    sha = save_multifile_suite(suite, json_path)
    assert len(sha) == 64
    reloaded = load_multifile_suite(json_path)
    assert reloaded["symbol_cases"]["256"] == suite["symbol_cases"]["256"]
    assert reloaded["patch4_cases"]["256"] == suite["patch4_cases"]["256"]

    model = create_anchor_kda2(
        "A5_anchorkda2_ssr",
        "dryrun",
        seed=42,
        overrides={"vocab_size": 50304},
    ).eval()
    model.set_inference_controls(fixed_logn=True, pp_swla_window=64)
    res = evaluate_multifile_suite(
        lambda x: model.forward_sequence(x)[0],
        suite,
        torch.device("cpu"),
        None,
    )
    sym = res["cross_file_symbol"]["256"]
    p4 = res["cross_file_patch4"]["256"]
    assert sym["n_cases"] == 4 and len(sym["real_item_hits"]) == 4
    assert len(sym["real_first_item_hits"]) == 4 and len(sym["swapped_first_item_hits"]) == 4
    assert p4["n_cases"] == 4 and len(p4["norm_item_hits"]) == 4
    assert len(p4["raw_item_margins"]) == 4 and len(p4["norm_item_margins"]) == 4
    assert 0.0 <= sym["real_exact_acc"] <= 1.0
    assert 0.0 <= p4["norm_acc"] <= 1.0

    # Verify duplicate-definition capping when n_cases_per_len > len(defs)
    capped = build_multifile_suite(
        val_bin,
        train_bin,
        eval_lens=(256,),
        depths=(0.1, 0.5, 0.9),
        n_cases_per_len=50,
        allow_duplicate_defs=False,
        seed=42,
    )
    fnames = [c.func_name for c in capped["symbol_cases"]["256"]]
    assert len(fnames) == capped["meta"]["n_clean_defs"] == len(set(fnames))


def test_multifile_handles_literal_endoftext_and_utf8_and_small_docs(tmp_path):
    """Literal '<|endoftext|>', UTF-8 comments before calls, and 180-249 tok docs must not crash."""
    enc = tiktoken.get_encoding("gpt2")
    docs = []
    for i in range(8):
        fn = f"parse_utf8_item_{i:02d}"
        code = (
            f"# token marker <|endoftext|> in comment\n"
            f"def {fn}(x):\n"
            f"    val = x + {i}\n"
            f"    return val * 2\n\n"
            + "# " + ("padding comment line for small doc range\n# " * 14) + "\n"
            + f"def driver_{i:02d}(items):\n"
            f"    prefix = 'éééé'; res = {fn}(len(items))\n"
            f"    return prefix, res\n"
        )
        docs.extend(enc.encode_ordinary(code))
        docs.append(EOT_ID)
    val_bin = tmp_path / "val_special.bin"
    np.asarray(docs, dtype=np.uint16).tofile(val_bin)
    suite = build_multifile_suite(val_bin, None, eval_lens=(256,), n_cases_per_len=6, seed=7)
    assert suite["meta"]["n_clean_defs"] == 8
    assert len(suite["symbol_cases"]["256"]) == 6
    # Verify counterfactual swap has no unnatural 20+ consecutive single-newline padding
    for c in suite["symbol_cases"]["256"]:
        assert [198] * 20 not in [c.swapped_prompt_ids[k : k + 20] for k in range(len(c.swapped_prompt_ids) - 20)]
