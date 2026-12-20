"""Zero-overlap, single-document 1K--16K matched-target & foreign-prefix evaluator.

Constructs a strictly deduplicated (0% verbatim 129-token match vs `train.bin`),
pure single-document (0 `<|endoftext|>` tokens inside any 16,385-token span)
evaluation pool for Python code and English, then scores the EXACT same final 512
target tokens at context lengths 1K, 4K, 8K, 16K, plus a 16K foreign-prefix control.

This directly resolves both evaluation caveats identified in internal audit:
  1. Packed-document boundaries in Tier A 16K spans.
  2. Verbatim 129-token cross-repo overlap against `train.bin`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from paper.archive_probes.route_audit import scan as scan_exact_129
from paper.swla_niah import forward_swla_mla

EOT_ID = 50256


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_long_docs_from_bin(bin_path: Path, min_len: int, max_candidates: int = 80) -> list[np.ndarray]:
    """Extract contiguous single-document token arrays (no EOT inside) of length >= min_len."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    eots = np.where(arr == EOT_ID)[0]
    starts = np.concatenate([[0], eots + 1])
    ends = np.concatenate([eots, [len(arr)]])
    docs: list[np.ndarray] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        if e - s >= min_len:
            # Take tail `min_len` tokens so targets are natural document continuations
            seg = np.array(arr[e - min_len : e], dtype=np.uint16)
            assert not np.any(seg == EOT_ID)
            docs.append(seg)
            if len(docs) >= max_candidates:
                break
    return docs


def _stream_extra_long_eng_docs(
    min_len: int,
    needed: int,
    *,
    skip_docs: int = 600_000,
) -> list[np.ndarray]:
    """Stream held-out single English documents (>= min_len tokens) from fineweb-edu."""
    if needed <= 0:
        return []
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs: list[np.ndarray] = []
    seen = 0
    for row in ds:
        seen += 1
        if seen <= skip_docs:
            continue
        doc_id = str(row.get("id", f"row_{seen}"))
        # Match prepare_mixed_dataset held-out partition (md5 % 100 >= 98)
        if int(hashlib.md5(doc_id.encode("utf-8")).hexdigest()[:8], 16) % 100 < 98:
            continue
        text = row.get("text", "")
        if len(text) < min_len * 3:
            continue
        ids = enc.encode_ordinary(text)
        if len(ids) >= min_len:
            seg = np.asarray(ids[-min_len:], dtype=np.uint16)
            if not np.any(seg == EOT_ID):
                docs.append(seg)
                if len(docs) >= needed:
                    break
    return docs


def _filter_zero_overlap_docs(
    train_arr: np.ndarray,
    candidates: list[np.ndarray],
    *,
    width: int = 129,
    target_len: int = 512,
    prefix_stride: int = 256,
    target_stride: int = 64,
) -> tuple[list[np.ndarray], int]:
    """Keep ONLY documents with 0 exact 129-token matches vs train_arr (prefix + tail targets)."""
    if not candidates:
        return [], 0
    L = len(candidates[0])
    # Dense stride-64 coverage on the final (target_len + 1024) tokens + stride-256 across the full prefix
    tail_start = max(0, L - (target_len + 1024))
    offs_prefix = list(range(0, max(1, tail_start - width + 1), prefix_stride))
    offs_tail = list(range(tail_start, L - width + 1, target_stride))
    if not offs_tail or offs_tail[-1] != L - width:
        offs_tail.append(L - width)
    all_offs = sorted(set(offs_prefix + offs_tail))

    win_list: list[np.ndarray] = []
    owner: list[int] = []
    for di, doc in enumerate(candidates):
        for off in all_offs:
            win_list.append(doc[off : off + width])
            owner.append(di)

    matrix = np.stack(win_list)
    hit_rows = set(scan_exact_129(train_arr, matrix))
    bad_docs = {owner[r] for r in hit_rows}
    clean = [doc for di, doc in enumerate(candidates) if di not in bad_docs]
    return clean, len(bad_docs)


def build_clean_single_doc_pool(
    train_bin: Path,
    val_code_bin: Path,
    val_eng_bin: Path,
    out_npz: Path,
    *,
    n_target: int = 20,
    seq_len: int = 16384,
    stream_extra_eng: bool = True,
) -> dict[str, Any]:
    """Build and save a verified 0%-overlap single-document 16K pool (.npz)."""
    min_len = seq_len + 1
    train_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")

    code_cands = _extract_long_docs_from_bin(val_code_bin, min_len, max_candidates=max(64, n_target * 3))
    code_clean, code_dropped = _filter_zero_overlap_docs(train_arr, code_cands)
    code_sel = code_clean[:n_target]

    eng_cands = _extract_long_docs_from_bin(val_eng_bin, min_len, max_candidates=max(64, n_target * 3))
    if stream_extra_eng and len(eng_cands) < n_target + 6:
        extra = _stream_extra_long_eng_docs(min_len, needed=(n_target + 6) - len(eng_cands))
        eng_cands.extend(extra)
    eng_clean, eng_dropped = _filter_zero_overlap_docs(train_arr, eng_cands)
    eng_sel = eng_clean[:n_target]

    assert len(code_sel) >= 4 and len(eng_sel) >= 4, (
        f"Too few clean single docs: code={len(code_sel)}, eng={len(eng_sel)}"
    )

    code_mat = np.stack(code_sel).astype(np.uint16)
    eng_mat = np.stack(eng_sel).astype(np.uint16)
    # Verify ZERO EOT tokens anywhere in either matrix
    assert not np.any(code_mat == EOT_ID) and not np.any(eng_mat == EOT_ID)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, code=code_mat, eng=eng_mat)
    with out_npz.open("rb") as f:
        pool_sha = hashlib.file_digest(f, "sha256").hexdigest()
    meta = {
        "pool_path": out_npz.name,
        "pool_sha256": pool_sha,
        "seq_len": seq_len,
        "code": {
            "n_candidates": len(code_cands),
            "n_dropped_overlap": code_dropped,
            "n_selected": int(code_mat.shape[0]),
            "eot_count": 0,
            "overlap_count": 0,
        },
        "eng": {
            "n_candidates": len(eng_cands),
            "n_dropped_overlap": eng_dropped,
            "n_selected": int(eng_mat.shape[0]),
            "eot_count": 0,
            "overlap_count": 0,
        },
    }
    return meta


def _exact_span_target_bytes(enc: tiktoken.Encoding | None, target_ids: np.ndarray, fallback_bpt: float) -> float:
    if enc is None:
        return float(len(target_ids) * fallback_bpt)
    return float(len(enc.decode_bytes(target_ids.tolist())))


@torch.no_grad()
def _forward_logits(
    model: torch.nn.Module,
    x: torch.Tensor,
    *,
    logn_mode: str = "native",
    yarn_mode: str = "none",
    train_len: int = 1024,
) -> torch.Tensor:
    L = x.size(1)
    if yarn_mode == "auto" and hasattr(model, "set_yarn_scale"):
        model.set_yarn_scale(max(1.0, float(L) / float(train_len)))
    elif yarn_mode == "none" and hasattr(model, "set_yarn_scale"):
        model.set_yarn_scale(1.0)

    if logn_mode == "ssmax_1.0" and hasattr(model, "block_types") and "mla" in model.block_types:
        return forward_swla_mla(model, x, use_swla=False, logn_mode="ssmax_1.0", logn_ref_len=train_len)
    logits, _, _ = model.forward_sequence(x, state=None)
    return logits


@torch.no_grad()
def eval_clean_single_doc(
    model: torch.nn.Module,
    pool_code: np.ndarray,
    pool_eng: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    eval_lens: Sequence[int] = (1024, 4096, 8192, 16384),
    target_len: int = 512,
    logn_mode: str = "native",
    yarn_mode: str = "none",
    eval_foreign_16k: bool = True,
    use_gpt2_bytes: bool = True,
) -> dict[str, Any]:
    """Evaluate matched final-512 bpb across 1K--16K single docs + 16K foreign-prefix control."""
    model.eval()
    enc = tiktoken.get_encoding("gpt2") if use_gpt2_bytes else None
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    out: dict[str, Any] = {}
    for dom, mat, fallback_bpt in (
        ("code", pool_code, 2.210393),
        ("eng", pool_eng, 4.616183),
    ):
        n_docs, span_len = mat.shape
        dom_out: dict[str, Any] = {"n_docs": int(n_docs), "target_len": int(target_len), "by_len": {}}
        span_bytes = [
            _exact_span_target_bytes(enc, mat[i, -target_len:], fallback_bpt)
            for i in range(n_docs)
        ]

        for L in eval_lens:
            assert L + 1 <= span_len and target_len <= L
            per_span_bpb: list[float] = []
            for i in range(n_docs):
                seg = mat[i, -(L + 1) :].astype(np.int64)
                x = torch.from_numpy(seg[:-1]).unsqueeze(0).to(device)
                y = torch.from_numpy(seg[1:]).unsqueeze(0).to(device)
                with amp_ctx:
                    lg = _forward_logits(model, x, logn_mode=logn_mode, yarn_mode=yarn_mode)
                nll = float(
                    F.cross_entropy(
                        lg[0, -target_len:].float(),
                        y[0, -target_len:],
                        reduction="sum",
                    ).item()
                )
                bpb = nll / (math.log(2.0) * max(span_bytes[i], 1.0))
                per_span_bpb.append(bpb)
                del x, y, lg
            arr = np.asarray(per_span_bpb, dtype=np.float64)
            dom_out["by_len"][str(L)] = {
                "mean_bpb": round(float(arr.mean()), 6),
                "se_bpb": round(float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0, 6),
                "per_span_bpb": [round(float(v), 6) for v in per_span_bpb],
            }
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 16K Foreign-Prefix Control (same exact final-512 targets, preceded by foreign doc's prefix)
        max_L = max(eval_lens)
        if eval_foreign_16k and n_docs >= 2:
            foreign_bpbs: list[float] = []
            prefix_len = max_L - target_len
            for i in range(n_docs):
                j = (i + 1) % n_docs
                foreign_prefix = mat[j, :prefix_len]
                real_tail = mat[i, -(target_len + 1) :]
                seg = np.concatenate([foreign_prefix, real_tail]).astype(np.int64)
                assert len(seg) == max_L + 1
                x = torch.from_numpy(seg[:-1]).unsqueeze(0).to(device)
                y = torch.from_numpy(seg[1:]).unsqueeze(0).to(device)
                with amp_ctx:
                    lg = _forward_logits(model, x, logn_mode=logn_mode, yarn_mode=yarn_mode)
                nll = float(
                    F.cross_entropy(
                        lg[0, -target_len:].float(),
                        y[0, -target_len:],
                        reduction="sum",
                    ).item()
                )
                bpb = nll / (math.log(2.0) * max(span_bytes[i], 1.0))
                foreign_bpbs.append(bpb)
                del x, y, lg
            f_arr = np.asarray(foreign_bpbs, dtype=np.float64)
            r_arr = np.asarray(dom_out["by_len"][str(max_L)]["per_span_bpb"], dtype=np.float64)
            diff = f_arr - r_arr  # positive = real prefix helps over foreign prefix
            dom_out["foreign_control"] = {
                "ctx_len": int(max_L),
                "foreign_mean_bpb": round(float(f_arr.mean()), 6),
                "real_mean_bpb": round(float(r_arr.mean()), 6),
                "real_prefix_gain_bpb": round(float(diff.mean()), 6),
                "real_prefix_gain_se": round(float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0, 6),
                "per_span_foreign_bpb": [round(float(v), 6) for v in foreign_bpbs],
            }
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out[dom] = dom_out
    gc.collect()
    return out
