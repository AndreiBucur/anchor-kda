"""Offline evaluation of matched Tier B checkpoints in a clean FP32 environment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tiktoken
import torch

from paper.tier_a_causal_suite import (_score_identical_targets, _score_lambada_full,
                                      _paired_bootstrap_ci, _mcnemar_exact)
from rung2_gpu.eval_suite import _load_checkpoint_model


def spans_from_validation(path, tokenizer, count=128, size=16385):
    """Take disjoint packed spans then a separate pool of single documents, one span each."""
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    cursor = count * size
    if cursor > len(tokens):
        raise ValueError(f"{path} has too few validation tokens for {count} packed spans")

    def span(start):
        ids = tokens[start:start+size].tolist()
        return dict(tokens=ids, target_bytes=len(tokenizer.decode_bytes(ids[-512:])))

    packed = [span(i * size) for i in range(count)]
    docs = []
    # Skip a possible partial document at the end of the packed section.
    ends = np.flatnonzero(tokens[cursor:] == tokenizer.eot_token) + cursor
    for a, b in zip(ends, ends[1:]):
        if b - a - 1 >= size:
            docs.append(span(a + 1))
            if len(docs) == count:
                break
    return {"packed": packed, "single_doc": docs}


def lambada_items(tokenizer):
    from datasets import load_dataset
    rows = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    items = []
    for row in rows:
        text = row["text"].strip()
        context = text.rsplit(" ", 1)[0]
        ids = tokenizer.encode_ordinary(text)
        start = len(tokenizer.encode_ordinary(context))
        assert 0 < start < len(ids) <= 1024
        items.append((ids, start))
    assert len(items) == 5153
    return items


def evaluate(checkpoint, pools, items, device):
    model, _ = _load_checkpoint_model(checkpoint, device)
    for blk in model.blocks:
        if hasattr(blk, "chunk_size"):
            blk.chunk_size = 16
    results = {}
    for pool, spans in pools.items():
        if len(spans) < 2:
            results[pool] = {"skipped": "fewer than two eligible spans", "n_spans": len(spans)}
            continue
        scores = {}
        for length in (1024, 16384):
            for mode in ("normal", "ssmax_1.0"):
                scores[f"{length}_{mode}"] = _score_identical_targets(
                    model, spans, length, 512, device, logn_mode=mode)
        results[pool] = scores
    hits, nll = _score_lambada_full(model, items, device)
    results["lambada"] = dict(item_hits=hits.tolist(), item_nll=nll.tolist(),
                              accuracy=float(hits.mean()), word_ppl=float(np.exp(nll.mean())))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("variant", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    from rung2_gpu.triton_ops import HAS_FLA_KDA
    if HAS_FLA_KDA and args.device.startswith("cuda"):
        raise RuntimeError("Run offline evaluation without FLA, as in the Tier A FP32 rerun.")
    meta = []
    for path in (args.baseline, args.variant):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        del ck["model"]
        ck["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        meta.append(ck)
    if meta[0]["variant"] != "base" or any(m["dry_run"] for m in meta):
        raise ValueError("Expected real baseline and treatment checkpoints")
    for field in ("seed", "tokens", "shared_sha256", "batch_sha256", "lr_scale"):
        if meta[0][field] != meta[1][field]:
            raise ValueError(f"Unmatched pair: {field}")
    tokenizer = tiktoken.get_encoding("gpt2")
    pools, hashes = {}, {}
    for domain in ("code", "eng"):
        path = args.data_dir / f"val_{domain}.bin"
        hashes[domain] = hashlib.sha256(path.read_bytes()).hexdigest()
        for kind, spans in spans_from_validation(path, tokenizer).items():
            pools[f"{domain}_{kind}"] = spans
    items = lambada_items(tokenizer)
    base, treatment = [evaluate(p, pools, items, torch.device(args.device))
                       for p in (args.baseline, args.variant)]
    paired = {"lambada": _mcnemar_exact(treatment["lambada"]["item_hits"], base["lambada"]["item_hits"])}
    for key in pools:
        if "skipped" not in base[key]:
            paired[key] = {m: _paired_bootstrap_ci(treatment[key][m]["per_span_bpb"], base[key][m]["per_span_bpb"])
                           for m in base[key]}
    with args.out.open("x") as f:
        json.dump(dict(checkpoints=meta, validation_sha256=hashes, base=base, variant=treatment, paired=paired),
                  f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
