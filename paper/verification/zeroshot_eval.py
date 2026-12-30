"""External zero-shot benchmark evaluation on the 4 intact 68M & 164M checkpoints.

Addresses common ICLR/TMLR reviewer requests for standard benchmarks beyond custom-prompt
500-item HellaSwag and LAMBADA:
  - WikiText-103 test perplexity & exact-byte bpb (non-overlapping 1,024-token chunks)
  - PIQA validation (1,838 items; acc & length-normalized acc_norm)
  - ARC-Easy test (2,376 items; acc & acc_norm)
  - WinoGrande validation (1,267 items; acc)
  - HellaSwag validation (first 2,000 items with custom activity-labeled
    `activity_label: ctx` prompt format; acc & acc_norm)

Every paired accuracy contrast reports exact two-sided McNemar p-value and 95% paired
percentile bootstrap CI (10,000 resamples).

Usage:
    python3 -m paper.zeroshot_eval --device cuda --dtype bf16
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from scipy.stats import binomtest

from experiments.checkpoint import _load_checkpoint_model

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
OUT_PATH = PAPER / "zeroshot_eval.json"

PAIRS = {
    "68m_s137": {
        "kimi": (
            "rung2_gpu/stage3_ckpts/kimi_kda_s137_final.pt",
            "df11a74ae5566d1cc757f1661b7d5c72aa66556ce6b4cd7f333997959e0c132f",
        ),
        "anchor": (
            "rung2_gpu/stage3_ckpts/nexus7_s137_final.pt",
            "8190d5dcbcd9963b34e73b32df093a7416ab144e42e94fbb8e149747d2fecf44",
        ),
    },
    "164m_s42": {
        "kimi": (
            "rung2_gpu/stage4_ckpts/c1_150m_kimi_final.pt",
            "d9b29ac799698663b0a158e1cac5a1ebb22c0f33de3ba7a0bedc7e08291cb009",
        ),
        "anchor": (
            "rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt",
            "fa773daa0f1c3ce29cc0692a35203434cda8e4a1ac93bb05d5e604c21e11afa3",
        ),
    },
}


def _paired_acc_stats(a_hits: list[int], b_hits: list[int], seed: int = 2026) -> dict[str, Any]:
    a = np.asarray(a_hits, dtype=np.int64)
    b = np.asarray(b_hits, dtype=np.int64)
    diff = a - b
    a_only = int((diff == 1).sum())
    b_only = int((diff == -1).sum())
    disc = a_only + b_only
    p_val = float(binomtest(a_only, disc).pvalue) if disc > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    boot = diff[idx].mean(1) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "anchor_acc_pct": round(float(a.mean() * 100.0), 2),
        "kimi_acc_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "anchor_only_wins": a_only,
        "kimi_only_wins": b_only,
        "mcnemar_p": p_val,
    }


@torch.no_grad()
def _score_continuation_batch(
    model: torch.nn.Module,
    enc: tiktoken.Encoding,
    items: list[tuple[str, list[str], int]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_len: int = 1024,
) -> dict[str, Any]:
    """Score multiple-choice items `(context, [choices], gold_idx)` with exact log-likelihood."""
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    hits_raw: list[int] = []
    hits_norm: list[int] = []

    for ctx, choices, gold in items:
        ctx_ids = enc.encode_ordinary(ctx)
        raw_scores: list[float] = []
        norm_scores: list[float] = []
        seqs: list[list[int]] = []
        starts: list[int] = []
        char_lens: list[int] = []

        for ch in choices:
            ch_str = ch if (not ctx or ctx.endswith((" ", "\n")) or ch.startswith((" ", "\n"))) else (" " + ch)
            full_ids = enc.encode_ordinary(ctx + ch_str)
            # Identify continuation slice even if BPE merges at boundary
            prefix_len = 0
            while prefix_len < len(ctx_ids) and prefix_len < len(full_ids) - 1 and full_ids[prefix_len] == ctx_ids[prefix_len]:
                prefix_len += 1
            if len(full_ids) > max_len:
                trim = len(full_ids) - max_len
                full_ids = full_ids[trim:]
                prefix_len = max(1, prefix_len - trim)
            if prefix_len == 0:
                prefix_len = 1
            seqs.append(full_ids)
            starts.append(prefix_len)
            char_lens.append(max(1, len(ch.strip())))

        # Pad choices of this single item into one mini-batch of size len(choices)
        L_max = max(len(s) for s in seqs)
        pad_id = enc.eot_token
        x = torch.full((len(seqs), L_max), pad_id, dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with amp_ctx:
            logits, _, _ = model.forward_sequence(x, state=None)
        logp = F.log_softmax(logits.float(), dim=-1)

        for bi, (s, st, clen) in enumerate(zip(seqs, starts, char_lens)):
            end = len(s)
            if end <= st:
                ll = -1e9
            else:
                tgt = x[bi, st:end]
                lp = logp[bi, st - 1 : end - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                ll = float(lp.sum().item())
            raw_scores.append(ll)
            norm_scores.append(ll / clen)

        hits_raw.append(int(int(np.argmax(raw_scores)) == gold))
        hits_norm.append(int(int(np.argmax(norm_scores)) == gold))

    return {
        "n": len(items),
        "acc": round(float(np.mean(hits_raw)), 5),
        "acc_norm": round(float(np.mean(hits_norm)), 5),
        "hits_raw": hits_raw,
        "hits_norm": hits_norm,
    }


@torch.no_grad()
def eval_wikitext103(
    model: torch.nn.Module,
    enc: tiktoken.Encoding,
    tokens: list[int],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    seq_len: int = 1024,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate non-overlapping 1,024-token chunks on WikiText-103 test split."""
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    n_chunks = (len(tokens) - 1) // seq_len
    arr = np.asarray(tokens[: n_chunks * seq_len + 1], dtype=np.int64)
    chunk_nll: list[float] = []
    chunk_bytes: list[int] = []
    chunk_bpb: list[float] = []

    for i0 in range(0, n_chunks, batch_size):
        i1 = min(n_chunks, i0 + batch_size)
        bx = np.stack([arr[i * seq_len : (i + 1) * seq_len] for i in range(i0, i1)])
        by = np.stack([arr[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(i0, i1)])
        x_t = torch.from_numpy(bx).to(device)
        y_t = torch.from_numpy(by).to(device)
        with amp_ctx:
            lg, _, _ = model.forward_sequence(x_t, state=None)
        loss_tok = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y_t.reshape(-1), reduction="none").view(i1 - i0, seq_len)
        for bi in range(i1 - i0):
            nll = float(loss_tok[bi].mean().item())
            nbytes = len(enc.decode_bytes(by[bi].tolist()))
            chunk_nll.append(nll)
            chunk_bytes.append(nbytes)
            chunk_bpb.append(nll * seq_len / math.log(2.0) / max(1, nbytes))

    mean_nll = float(np.mean(chunk_nll))
    total_bits = sum(nll * seq_len / math.log(2.0) for nll in chunk_nll)
    exact_bpb = total_bits / max(1, sum(chunk_bytes))
    return {
        "n_chunks": n_chunks,
        "n_tokens": n_chunks * seq_len,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 4),
        "exact_bpb": round(exact_bpb, 6),
        "per_chunk_bpb": [round(x, 6) for x in chunk_bpb],
    }


def load_benchmarks(enc: tiktoken.Encoding, hellaswag_n: int = 2000) -> dict[str, Any]:
    from datasets import load_dataset

    # 1. WikiText-103 test
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_text = "\n".join(x["text"] for x in wt if x["text"].strip())
    wt_tokens = enc.encode_ordinary(wt_text)

    # 2. PIQA validation
    piqa_ds = load_dataset("baber/piqa", split="validation")
    piqa_items = [(f"Question: {r['goal']}\nAnswer:", [r["sol1"], r["sol2"]], int(r["label"])) for r in piqa_ds]

    # 3. ARC-Easy test
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_items = []
    for r in arc_ds:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if r["answerKey"] in labels:
            gold = labels.index(r["answerKey"])
            arc_items.append((f"Question: {r['question']}\nAnswer:", texts, gold))

    # 4. WinoGrande validation (xl / debiased)
    wg_ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    wg_items = []
    for r in wg_ds:
        sent = r["sentence"]
        if "_" not in sent or r["answer"] not in ("1", "2"):
            continue
        pre, post = sent.split("_", 1)
        # Standard lm-eval formulation: context = prefix + option, target = suffix
        # Wait: standard WinoGrande compares log P(post | pre + opt1) vs log P(post | pre + opt2).
        # Store as special tuple handled below!
        wg_items.append((pre, [r["option1"], r["option2"]], post, int(r["answer"]) - 1))

    # 5. HellaSwag validation (custom activity-labeled `activity_label + ": " + ctx`)
    hs_ds = load_dataset("Rowan/hellaswag", split="validation")
    hs_items = []
    for i, r in enumerate(hs_ds):
        if i >= hellaswag_n:
            break
        ctx = f"{r['activity_label']}: {r['ctx']}"
        hs_items.append((ctx, list(r["endings"]), int(r["label"])))

    return {
        "wikitext103_tokens": wt_tokens,
        "piqa": piqa_items,
        "arc_easy": arc_items,
        "winogrande": wg_items,
        "hellaswag_std": hs_items,
    }


@torch.no_grad()
def _score_winogrande(
    model: torch.nn.Module,
    enc: tiktoken.Encoding,
    items: list[tuple[str, list[str], str, int]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    """Standard WinoGrande scoring: argmax_i log P(suffix | prefix + option_i)."""
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    hits: list[int] = []
    pad_id = enc.eot_token
    for pre, opts, post, gold in items:
        seqs, starts = [], []
        for opt in opts:
            p_str = pre + opt
            p_ids = enc.encode_ordinary(p_str)
            full_ids = enc.encode_ordinary(p_str + post)
            st = 0
            while st < len(p_ids) and st < len(full_ids) - 1 and full_ids[st] == p_ids[st]:
                st += 1
            seqs.append(full_ids)
            starts.append(max(1, st))
        L_max = max(len(s) for s in seqs)
        x = torch.full((2, L_max), pad_id, dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        with amp_ctx:
            logits, _, _ = model.forward_sequence(x, state=None)
        logp = F.log_softmax(logits.float(), dim=-1)
        scores = []
        for bi, (s, st) in enumerate(zip(seqs, starts)):
            tgt = x[bi, st : len(s)]
            lp = logp[bi, st - 1 : len(s) - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores.append(float(lp.sum().item()))
        hits.append(int(int(np.argmax(scores)) == gold))
    return {"n": len(items), "acc": round(float(np.mean(hits)), 5), "hits": hits}


@torch.no_grad()
def evaluate_single_model_zeroshot(
    model: torch.nn.Module,
    enc: tiktoken.Encoding,
    benches: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one model on WikiText-103, PIQA, ARC-Easy, WinoGrande, and standard HellaSwag."""
    model.eval()
    wt = eval_wikitext103(model, enc, benches["wikitext103_tokens"], device, amp_dtype)
    piqa = _score_continuation_batch(model, enc, benches["piqa"], device, amp_dtype)
    arc = _score_continuation_batch(model, enc, benches["arc_easy"], device, amp_dtype)
    wg = _score_winogrande(model, enc, benches["winogrande"], device, amp_dtype)
    hs = _score_continuation_batch(model, enc, benches["hellaswag_std"], device, amp_dtype)
    raw = {"wikitext103": wt, "piqa": piqa, "arc_easy": arc, "winogrande": wg, "hellaswag_std": hs}
    summary = {
        "wikitext103": {k: v for k, v in wt.items() if k != "per_chunk_bpb"},
        "piqa": {"n": piqa["n"], "acc": piqa["acc"], "acc_norm": piqa["acc_norm"]},
        "arc_easy": {"n": arc["n"], "acc": arc["acc"], "acc_norm": arc["acc_norm"]},
        "winogrande": {"n": wg["n"], "acc": wg["acc"]},
        "hellaswag_std": {"n": hs["n"], "acc": hs["acc"], "acc_norm": hs["acc_norm"]},
    }
    return raw, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Standard zero-shot benchmark evaluation on saved checkpoints.")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--dtype", default="bf16", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--hellaswag-n", type=int, default=2000)
    parser.add_argument("--ckpt-root",type=Path,default=REPO,help="Root of the historical checkpoint tree")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "CUDA requested (--device cuda) but no CUDA device is available.\n")
    if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        parser.exit(1, "MPS requested (--device mps) but no MPS device is available.\n")

    verified_ckpts: dict[tuple[str, str], tuple[Path, str]] = {}
    for pname, roles in PAIRS.items():
        for role in ("kimi", "anchor"):
            rel, expected_sha = roles[role]
            ckpt_path = args.ckpt_root / rel
            if not ckpt_path.is_file():
                parser.exit(1, f"Missing required checkpoint for {pname} {role}: {ckpt_path}\n")
            with ckpt_path.open("rb") as f:
                actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
            if actual_sha != expected_sha:
                parser.exit(1, f"SHA-256 mismatch for {pname} {role}: got {actual_sha}, expected {expected_sha}\n")
            verified_ckpts[(pname, role)] = (ckpt_path, actual_sha)

    amp_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    enc = tiktoken.get_encoding("gpt2")
    print("[zeroshot] Loading standard benchmark splits...", flush=True)
    benches = load_benchmarks(enc, hellaswag_n=args.hellaswag_n)
    print(
        f"[zeroshot] Loaded: WT103={len(benches['wikitext103_tokens'])} tok, "
        f"PIQA={len(benches['piqa'])}, ARC-E={len(benches['arc_easy'])}, "
        f"WG={len(benches['winogrande'])}, HS={len(benches['hellaswag_std'])}",
        flush=True,
    )

    report: dict[str, Any] = {
        "meta": {"device": str(device), "dtype": args.dtype, "hellaswag_n": args.hellaswag_n},
        "pairs": {},
    }

    for pname, roles in PAIRS.items():
        pair_raw: dict[str, Any] = {}
        pair_summary: dict[str, Any] = {}
        for role in ("kimi", "anchor"):
            ckpt_path, actual_sha = verified_ckpts[(pname, role)]
            print(f"[zeroshot] Evaluating {pname} {role} ({actual_sha[:12]})...", flush=True)
            model, _ = _load_checkpoint_model(ckpt_path, device)
            raw, summ = evaluate_single_model_zeroshot(model, enc, benches, device, amp_dtype)
            pair_raw[role] = raw
            pair_summary[role] = {"sha256": actual_sha, **summ}
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Paired stats (Anchor minus Kimi)
        a_wt = np.asarray(pair_raw["anchor"]["wikitext103"]["per_chunk_bpb"])
        k_wt = np.asarray(pair_raw["kimi"]["wikitext103"]["per_chunk_bpb"])
        rng = np.random.default_rng(2026)
        wt_d = a_wt - k_wt
        wt_boot = wt_d[rng.integers(0, len(wt_d), size=(10000, len(wt_d)))].mean(1)
        wt_lo, wt_hi = np.percentile(wt_boot, [2.5, 97.5])

        pair_summary["paired_anchor_minus_kimi"] = {
            "wikitext103_bpb": {
                "mean_diff": round(float(wt_d.mean()), 6),
                "ci95": [round(float(wt_lo), 6), round(float(wt_hi), 6)],
                "ppl_ratio": round(pair_summary["anchor"]["wikitext103"]["ppl"] / pair_summary["kimi"]["wikitext103"]["ppl"], 4),
            },
            "piqa_acc_norm": _paired_acc_stats(pair_raw["anchor"]["piqa"]["hits_norm"], pair_raw["kimi"]["piqa"]["hits_norm"]),
            "piqa_acc": _paired_acc_stats(pair_raw["anchor"]["piqa"]["hits_raw"], pair_raw["kimi"]["piqa"]["hits_raw"]),
            "arc_easy_acc_norm": _paired_acc_stats(pair_raw["anchor"]["arc_easy"]["hits_norm"], pair_raw["kimi"]["arc_easy"]["hits_norm"]),
            "arc_easy_acc": _paired_acc_stats(pair_raw["anchor"]["arc_easy"]["hits_raw"], pair_raw["kimi"]["arc_easy"]["hits_raw"]),
            "winogrande_acc": _paired_acc_stats(pair_raw["anchor"]["winogrande"]["hits"], pair_raw["kimi"]["winogrande"]["hits"]),
            "hellaswag_std_acc_norm": _paired_acc_stats(pair_raw["anchor"]["hellaswag_std"]["hits_norm"], pair_raw["kimi"]["hellaswag_std"]["hits_norm"]),
        }
        report["pairs"][pname] = pair_summary

    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {args.out}")


if __name__ == "__main__":
    main()
