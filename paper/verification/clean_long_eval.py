"""Single-document matched-target evaluation against a named reference archive.

New pools exclude every exact 129-token match, including prefix matches.
The historical clean_single_doc_16k.json used a sampled screen and a
different supplemental split. Its reported zeros do not certify its rows.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from paper.exact_overlap import match_offsets
from paper.swla_niah import forward_swla_mla

EOT_ID = 50256
WIDTH = 129
FINEWEB_SKIP = 600_000
FINEWEB = {
    "path": "HuggingFaceFW/fineweb-edu",
    "name": "sample-10BT",
    "split": "train",
    "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
}


@dataclass
class _Candidate:
    tokens: np.ndarray
    source: str
    source_row: int
    token_start: int
    id_sha256: str | None = None

    def provenance(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_row": self.source_row,
            "token_start": self.token_start,
            "id_sha256": self.id_sha256,
            "tokens_sha256": hashlib.sha256(self.tokens.astype("<u2", copy=False)).hexdigest(),
        }


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _extract_long_docs_from_bin(bin_path: Path, min_len: int, max_candidates: int = 80) -> list[_Candidate]:
    """Record absolute token offsets. The validation bins do not retain source IDs."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    eots = np.flatnonzero(arr == EOT_ID)
    starts = np.concatenate([[0], eots + 1])
    ends = np.concatenate([eots, [len(arr)]])
    docs = []
    for row, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        if e - s >= min_len:
            start = e - min_len
            docs.append(_Candidate(arr[start:e].copy(), "validation_bin", row, start))
            if len(docs) >= max_candidates:
                break
    return docs


def _stream_extra_long_eng_docs(
    min_len: int,
    needed: int,
    *,
    skip_docs: int = FINEWEB_SKIP,
) -> list[_Candidate]:
    """Select stable validation IDs. The row skip alone is not a split rule."""
    if needed <= 0:
        return []
    from datasets import load_dataset

    from experiments.data import _is_val_hash

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset(**FINEWEB, streaming=True)
    docs = []
    seen_ids = set()
    for i, row in enumerate(ds):
        if i < skip_docs:
            continue
        identity = row.get("id") or row.get("url")
        if not identity or not _is_val_hash(str(identity)):
            continue
        key = hashlib.sha256(str(identity).encode("utf-8")).hexdigest()
        text = row.get("text") or ""
        if key in seen_ids or len(text) < max(120, min_len * 3):
            continue
        ids = enc.encode_ordinary(text)
        if len(ids) >= min_len:
            seg = np.asarray(ids[-min_len:], dtype=np.uint16)
            if not np.any(seg == EOT_ID):
                docs.append(_Candidate(seg, "fineweb_edu", i, len(ids) - min_len, key))
                seen_ids.add(key)
                if len(docs) >= needed:
                    break
    return docs


def _match_counts(train: np.ndarray, docs: list[np.ndarray], width: int) -> list[int]:
    return [int(np.count_nonzero(row >= 0)) for row in match_offsets(train, docs, width)]


def _filter_zero_overlap_docs(
    train_arr: np.ndarray,
    candidates: list[np.ndarray],
    *,
    width: int = WIDTH,
    target_len: int = 512,
    prefix_stride: int = 1,
    target_stride: int = 1,
) -> tuple[list[np.ndarray], int]:
    """Compatibility helper. Legacy sampling arguments no longer reduce coverage."""
    counts = _match_counts(train_arr, candidates, width)
    clean = [doc for doc, count in zip(candidates, counts, strict=True) if not count]
    return clean, len(candidates) - len(clean)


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
    """Select document tails after one exhaustive pass over the supplied reference."""
    min_len = seq_len + 1
    if min_len < WIDTH:
        raise ValueError(f"Pool rows must have at least {WIDTH} tokens")
    train_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    bins = {"code": val_code_bin, "eng": val_eng_bin}
    candidates = {
        dom: _extract_long_docs_from_bin(path, min_len, max_candidates=max(64, n_target * 3))
        for dom, path in bins.items()
    }
    if stream_extra_eng:
        needed = n_target + 6 - len(candidates["eng"])
        candidates["eng"].extend(_stream_extra_long_eng_docs(min_len, needed))

    counts = iter(_match_counts(train_arr, [c.tokens for rows in candidates.values() for c in rows], WIDTH))
    meta = {
        "pool_path": out_npz.name,
        "train_sha256": _sha256(train_bin),
        "train_tokens": int(train_arr.size),
        "seq_len": seq_len,
        "window_tokens": WIDTH,
        "stride_tokens": 1,
        "selection": "document_tail",
        "n_target": n_target,
        "stream_extra_eng": stream_extra_eng,
        "supplement": {
            **FINEWEB,
            "partition": "experiments.data._is_val_hash(id or url)",
            "skip_docs": FINEWEB_SKIP,
            "tokenizer": "gpt2",
        } if stream_extra_eng else None,
    }
    matrices = {}
    seen = set()
    for dom, docs in candidates.items():
        selected, origins = [], []
        dropped = duplicates = 0
        for doc in docs:
            count = next(counts)
            if count:
                dropped += 1
                continue
            origin = doc.provenance()
            if origin["tokens_sha256"] in seen:
                duplicates += 1
                continue
            if len(selected) < n_target:
                seen.add(origin["tokens_sha256"])
                selected.append(doc.tokens)
                origins.append(dict(origin, matching_starts=count))
        if len(selected) < 4:
            raise ValueError(f"Too few distinct retained {dom} documents: {len(selected)}")
        matrices[dom] = np.stack(selected)
        meta[dom] = {
            "validation_bin_sha256": _sha256(bins[dom]),
            "n_candidates": len(docs),
            "n_dropped_overlap": dropped,
            "n_dropped_duplicate": duplicates,
            "n_unused": len(docs) - dropped - duplicates - len(selected),
            "n_selected": len(selected),
            "eot_count": int(np.count_nonzero(matrices[dom] == EOT_ID)),
            "overlap_count": sum(row["matching_starts"] for row in origins),
            "rows": origins,
        }
        if meta[dom]["eot_count"] or meta[dom]["overlap_count"]:
            raise ValueError(f"Unexpected boundary or overlap in retained {dom} documents")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **matrices)
    meta["pool_sha256"] = _sha256(out_npz)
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
    if logn_mode not in ("native", "ssmax_1.0"):
        raise ValueError(f"Unsupported logn_mode: {logn_mode!r}")
    if yarn_mode not in ("none", "auto"):
        raise ValueError(f"Unsupported yarn_mode: {yarn_mode!r}")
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
    legacy_foreign_control: bool = False,
    use_gpt2_bytes: bool = True,
) -> dict[str, Any]:
    """Evaluate matched targets and exchange only context beyond the 1K baseline.

    For historical reproduction, legacy_foreign_control=True uses one donor
    and retains only one real context token before the first label.
    """
    if not eval_lens or not 0 < target_len <= min(eval_lens):
        raise ValueError("Require at least one context and a positive target length within every context")
    if logn_mode not in ("native", "ssmax_1.0"):
        raise ValueError(f"Unsupported logn_mode: {logn_mode!r}")
    if yarn_mode not in ("none", "auto"):
        raise ValueError(f"Unsupported yarn_mode: {yarn_mode!r}")
    model.eval()
    enc = tiktoken.get_encoding("gpt2") if use_gpt2_bytes else None
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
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

        dom_out["target_bytes"] = span_bytes
        dom_out["byte_source"] = "gpt2_decode_bytes" if enc is not None else "estimated"

        def score(seg: np.ndarray, i: int, byte_counts=span_bytes) -> float:
            tokens = torch.from_numpy(seg.astype(np.int64)).to(device)
            with amp_ctx:
                lg = _forward_logits(model, tokens[:-1].unsqueeze(0), logn_mode=logn_mode, yarn_mode=yarn_mode)
            nll = F.cross_entropy(lg[0, -target_len:].float(), tokens[-target_len:], reduction="sum")
            return float(nll.item()) / (math.log(2.0) * max(byte_counts[i], 1.0))

        by_length = {}
        for L in eval_lens:
            if L + 1 > span_len:
                raise ValueError(f"Context {L} exceeds pool width {span_len}")
            per_span_bpb = [score(mat[i, -(L + 1):], i) for i in range(n_docs)]
            arr = by_length[L] = np.asarray(per_span_bpb, dtype=np.float64)
            dom_out["by_len"][str(L)] = {
                "mean_bpb": round(float(arr.mean()), 6),
                "se_bpb": round(float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0, 6),
                "per_span_bpb": [round(float(v), 6) for v in per_span_bpb],
            }
            if device.type == "cuda":
                torch.cuda.empty_cache()

        max_L = max(eval_lens)
        short = max(1024, target_len) if max_L > 1024 else min(eval_lens)
        if eval_foreign_16k and n_docs >= 2 and (short < max_L or legacy_foreign_control):
            keep = (target_len if legacy_foreign_control else short) + 1
            n_donors = 1 if legacy_foreign_control else min(3, n_docs - 1)
            donors = [[(i + j + 1) % n_docs for j in range(n_donors)] for i in range(n_docs)]
            scores = np.empty((n_docs, n_donors), dtype=np.float64)
            for i, donor_ids in enumerate(donors):
                for k, j in enumerate(donor_ids):
                    if legacy_foreign_control:
                        prefix = mat[j, :max_L - target_len]
                    else:
                        prefix = mat[j, -(max_L + 1) : -keep]
                    scores[i, k] = score(np.concatenate([prefix, mat[i, -keep:]]), i)
            f_arr = scores.mean(axis=1)
            r_arr = by_length[max_L]
            if legacy_foreign_control:
                # The original contrast used rounded real BPB and unrounded donor BPB.
                r_arr = np.asarray(dom_out["by_len"][str(max_L)]["per_span_bpb"])
            diff = f_arr - r_arr
            control = dom_out["foreign_control"] = {
                "mode": "legacy_one_context_token" if legacy_foreign_control else "matched_short_context",
                "ctx_len": int(max_L),
                "real_suffix_tokens_including_labels": int(keep),
                "donor_indices": donors,
                "per_span_donor_bpb": scores.round(6).tolist(),
                "foreign_mean_bpb": round(float(f_arr.mean()), 6),
                "real_mean_bpb": round(float(r_arr.mean()), 6),
                "real_prefix_gain_bpb": round(float(diff.mean()), 6),
                "real_prefix_gain_se": round(float(diff.std(ddof=1) / math.sqrt(n_docs)), 6),
                "per_span_foreign_bpb": f_arr.round(6).tolist(),
            }
            if not legacy_foreign_control:
                baseline = by_length.get(short)
                if baseline is None:
                    baseline = np.array([score(mat[i, -(short + 1):], i) for i in range(n_docs)])
                control.update(
                    short_ctx_len=int(short),
                    short_mean_bpb=round(float(baseline.mean()), 6),
                    real_minus_short_bpb=round(float((r_arr - baseline).mean()), 6),
                    foreign_minus_short_bpb=round(float((f_arr - baseline).mean()), 6),
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out[dom] = dom_out
    gc.collect()
    return out
