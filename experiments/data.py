"""Construct the mixed Python and English stream."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

VOCAB_SIZE = 50304  # Standard GPT-2 BPE padded to multiple of 64 (uint16-safe!)


def _is_val_hash(key: str, mod: int = 20) -> bool:
    return (int(hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod) == 0


def _fallback_key(txt: str) -> str:
    return hashlib.md5(txt[:64].encode("utf-8", errors="ignore")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def prepare_mixed_dataset(
    data_dir: Path,
    target_train_tokens: int = 105_000_000,
    target_val_each: int = 2_500_000,
    dry_run: bool = False,
    require_ids: bool = False,
    code_revision: str | None = None,
    eng_revision: str | None = None,
) -> dict[str, Any]:
    """Stream 50% real Python (`codeparrot-clean`) + 50% real English (`fineweb-edu`) into uint16 .bin files."""
    meta_path = data_dir / "meta.json"
    if (
        meta_path.exists()
        and (data_dir / "train.bin").exists()
        and (data_dir / "val_code.bin").exists()
        and (data_dir / "val_eng.bin").exists()
    ):
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_dry = bool(cached.get("dry_run", cached.get("vocab_size") == 4096))
        cached_revs = cached.get("revisions") or {}
        if (
            cached_dry == dry_run
            and (
                dry_run
                or (
                    cached.get("train_tokens", 0) >= target_train_tokens
                    and cached.get("val_code_tokens", 0) >= target_val_each
                    and cached.get("val_eng_tokens", 0) >= target_val_each
                    and bool(cached.get("require_ids", require_ids)) == require_ids
                    and cached_revs.get("code") == code_revision
                    and cached_revs.get("eng") == eng_revision
                )
            )
        ):
            print(f"[Data] Reusing cached dataset in {data_dir}", flush=True)
            return cached
        raise FileExistsError(
            f"Cached dataset in {data_dir} does not match requested parameters; use a fresh output directory"
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        rng = np.random.default_rng(42)
        for name, n in [("train.bin", 40_000), ("val_code.bin", 12_000), ("val_eng.bin", 12_000)]:
            tmp = data_dir / f".{name}.tmp"
            rng.integers(1, 4096, size=n, dtype=np.uint16).tofile(tmp)
            tmp.replace(data_dir / name)
        meta = {
            "dry_run": True,
            "vocab_size": 4096,
            "train_tokens": 40_000,
            "val_code_tokens": 12_000,
            "val_eng_tokens": 12_000,
            "bytes_per_tok_code": 3.5,
            "bytes_per_tok_eng": 4.2,
        }
        _atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")
        return meta

    import tiktoken
    from datasets import load_dataset

    t0 = time.perf_counter()
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    print(
        f"[Data] Streaming {target_train_tokens / 1e6:.1f}M train tokens (50% Python + 50% FineWeb-Edu) "
        f"+ {target_val_each / 1e6:.1f}M val each...",
        flush=True,
    )
    ds_code = iter(
        load_dataset(
            "codeparrot/codeparrot-clean", revision=code_revision, split="train", streaming=True
        )
    )
    ds_eng = iter(
        load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            revision=eng_revision,
            split="train",
            streaming=True,
        )
    )

    half_train = target_train_tokens // 2
    code_tr_tok = code_va_tok = code_va_bytes = 0
    eng_tr_tok = eng_va_tok = eng_va_bytes = 0

    tr_tmp = data_dir / ".train.bin.tmp"
    vc_tmp = data_dir / ".val_code.bin.tmp"
    ve_tmp = data_dir / ".val_eng.bin.tmp"

    buf_tr: list[int] = []
    buf_vc: list[int] = []
    buf_ve: list[int] = []
    FLUSH = 2_000_000

    def _flush(fh, buf: list[int]) -> None:
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(fh)
            buf.clear()

    def _step_code(f_tr, f_vc) -> bool:
        nonlocal code_tr_tok, code_va_tok, code_va_bytes
        if code_tr_tok >= half_train and code_va_tok >= target_val_each:
            return False
        try:
            row = next(ds_code)
        except StopIteration as exc:
            raise RuntimeError(
                f"CodeParrot stream exhausted early (train={code_tr_tok}/{half_train}, val={code_va_tok}/{target_val_each})"
            ) from exc
        txt = row.get("content") or ""
        if len(txt) < 120:
            return True
        if require_ids and not (row.get("repo_name") or row.get("path")):
            return True
        repo = str(row.get("repo_name") or row.get("path") or _fallback_key(txt))
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        if _is_val_hash(repo):
            if code_va_tok < target_val_each:
                buf_vc.extend(ids)
                code_va_tok += len(ids)
                code_va_bytes += len(txt.encode("utf-8", errors="ignore"))
                if len(buf_vc) >= FLUSH:
                    _flush(f_vc, buf_vc)
        else:
            if code_tr_tok < half_train:
                buf_tr.extend(ids)
                code_tr_tok += len(ids)
                if len(buf_tr) >= FLUSH:
                    _flush(f_tr, buf_tr)
        return True

    def _step_eng(f_tr, f_ve) -> bool:
        nonlocal eng_tr_tok, eng_va_tok, eng_va_bytes
        if eng_tr_tok >= half_train and eng_va_tok >= target_val_each:
            return False
        try:
            row = next(ds_eng)
        except StopIteration as exc:
            raise RuntimeError(
                f"FineWeb-Edu stream exhausted early (train={eng_tr_tok}/{half_train}, val={eng_va_tok}/{target_val_each})"
            ) from exc
        txt = row.get("text") or ""
        if len(txt) < 120:
            return True
        if require_ids and not (row.get("id") or row.get("url")):
            return True
        doc_id = str(row.get("id") or row.get("url") or _fallback_key(txt))
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        if _is_val_hash(doc_id):
            if eng_va_tok < target_val_each:
                buf_ve.extend(ids)
                eng_va_tok += len(ids)
                eng_va_bytes += len(txt.encode("utf-8", errors="ignore"))
                if len(buf_ve) >= FLUSH:
                    _flush(f_ve, buf_ve)
        else:
            if eng_tr_tok < half_train:
                buf_tr.extend(ids)
                eng_tr_tok += len(ids)
                if len(buf_tr) >= FLUSH:
                    _flush(f_tr, buf_tr)
        return True

    last_log = time.perf_counter()
    try:
        with tr_tmp.open("wb") as f_tr, vc_tmp.open("wb") as f_vc, ve_tmp.open("wb") as f_ve:
            while True:
                did_code = _step_code(f_tr, f_vc)
                did_eng = _step_eng(f_tr, f_ve)
                if not did_code and not did_eng:
                    break
                if time.perf_counter() - last_log > 15.0:
                    last_log = time.perf_counter()
                    print(
                        f"  [Data] code_tr={code_tr_tok / 1e6:.1f}M eng_tr={eng_tr_tok / 1e6:.1f}M | "
                        f"val_code={code_va_tok / 1e6:.2f}M val_eng={eng_va_tok / 1e6:.2f}M "
                        f"({time.perf_counter() - t0:.0f}s)",
                        flush=True,
                    )

            _flush(f_tr, buf_tr)
            _flush(f_vc, buf_vc)
            _flush(f_ve, buf_ve)
    except Exception:
        for tmp in (tr_tmp, vc_tmp, ve_tmp):
            tmp.unlink(missing_ok=True)
        raise

    tr_tmp.replace(data_dir / "train.bin")
    vc_tmp.replace(data_dir / "val_code.bin")
    ve_tmp.replace(data_dir / "val_eng.bin")

    meta = {
        "dry_run": False,
        "require_ids": require_ids,
        "vocab_size": VOCAB_SIZE,
        "revisions": {"code": code_revision, "eng": eng_revision},
        "train_tokens": code_tr_tok + eng_tr_tok,
        "train_code_tokens": code_tr_tok,
        "train_eng_tokens": eng_tr_tok,
        "val_code_tokens": code_va_tok,
        "val_eng_tokens": eng_va_tok,
        "bytes_per_tok_code": round(code_va_bytes / max(code_va_tok, 1), 6),
        "bytes_per_tok_eng": round(eng_va_bytes / max(eng_va_tok, 1), 6),
        "prep_wall_s": round(time.perf_counter() - t0, 1),
    }
    _atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")
    print(f"[Data] Done in {meta['prep_wall_s']}s: {json.dumps(meta)}", flush=True)
    return meta


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--code-revision", help="CodeParrot dataset commit")
    parser.add_argument("--eng-revision", help="FineWeb-Edu dataset commit")
    args = parser.parse_args()
    try:
        args.root.mkdir(parents=True, exist_ok=False)
        prepare_mixed_dataset(
            args.root / "data",
            1_010_000_000,
            3_000_000,
            require_ids=True,
            code_revision=args.code_revision,
            eng_revision=args.eng_revision,
        )
        signatures = {}
        for part in ("train", "val_code", "val_eng"):
            rel = f"data/{part}.bin"
            with (args.root / rel).open("rb") as stream:
                signatures[rel] = hashlib.file_digest(stream, "sha256").hexdigest()
        _atomic_write_text(args.root / "verified.json", json.dumps(signatures, indent=2))
    except (FileExistsError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
