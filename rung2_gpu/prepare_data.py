"""Zero-Waste Rung-2 Data Preparation & Verification Pipeline (`rung2_gpu/prepare_data.py`).

Prepares flat uint16/int32 binary token memmaps (`train.bin`, `val.bin`) + `meta.json`
100% compatible with `MemmapTokenStream` in `rung2_gpu/train_cuda.py`.

Supported sources (`--source`):
  - `local`: Recursively collects `.py`, `.ts`, `.js`, `.md` files from `--local-dir` with
             strict deterministic top-level directory/filename SHA-256 95/5 holdout (zero leakage).
  - `hf`:    Streams HuggingFace datasets (e.g., `bigcode/starcoderdata`,
             `codeparrot/github-code-clean`, `HuggingFaceFW/fineweb-edu`) via
             `datasets.load_dataset(..., streaming=True)` with zero full-dataset disk blowup.

Supported tokenizers (`--tokenizer`):
  - `local_bpe`:       Self-contained `FastByteBPE` (zero extra dependencies, default vocab=4096)
  - `tiktoken_gpt2`:   OpenAI `gpt2` BPE (native 50,304 or lossless compact remap to e.g. 32,768)
  - `tiktoken_cl100k`: OpenAI `cl100k_base` BPE (auto lossless compact remap to 32,768/50,304, or native int32)
  - `hf_bpe`:          Fast Rust `tokenizers` ByteLevel BPE (default vocab=32,768)

Examples:
  # Local Mac dry-run test
  python3 rung2_gpu/prepare_data.py --source local --local-dir islands/ \
      --tokenizer local_bpe --out-dir rung2_gpu/tmp_data --verify

  # H100 2B-token StarCoderData Python stream (32,768 vocab, uint16, zero disk blowup)
  python3 rung2_gpu/prepare_data.py --source hf --dataset bigcode/starcoderdata \
      --subset python --max-tokens 2000000000 --tokenizer hf_bpe --vocab-size 32768 \
      --out-dir /data/starcoder_py --verify

  # Standalone verification of an existing dataset directory
  python3 rung2_gpu/prepare_data.py --verify --out-dir /data/starcoder_py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

import numpy as np

# Ensure repository root is importable regardless of invocation style
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rung1.bpe_tokenizer import FastByteBPE

DEFAULT_EXTENSIONS = (".py", ".ts", ".js", ".md")
SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".tox",
}
TEXT_CANDIDATE_FIELDS = ("content", "text", "code", "body")
REPO_GROUP_FIELDS = ("max_stars_repo_name", "repo_name", "repository_name", "repo", "repository", "url", "id")


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def _dtype_for_vocab(vocab_size: int) -> np.dtype:
    return np.dtype(np.uint16 if vocab_size <= 65535 else np.int32)


class ChunkedBinWriter:
    """Streams token IDs directly to a flat binary memmap-compatible file with bounded RAM."""

    def __init__(self, path: Path, vocab_size: int, flush_tokens: int = 1_000_000):
        self.path = path
        self.vocab_size = vocab_size
        self.dtype = _dtype_for_vocab(vocab_size)
        self.flush_tokens = flush_tokens
        self._buf: list[int] = []
        self.total_tokens = 0
        self.total_bytes = 0
        self.total_docs = 0
        self.min_id: Optional[int] = None
        self.max_id: Optional[int] = None
        self._fh = path.open("wb")

    def add_doc(self, ids: list[int], raw_utf8_bytes: int, sep_token: Optional[int] = None) -> int:
        if not ids:
            return 0
        if sep_token is not None:
            self._buf.append(sep_token)
            added = len(ids) + 1
        else:
            added = len(ids)
        self._buf.extend(ids)
        self.total_bytes += raw_utf8_bytes
        self.total_docs += 1
        if len(self._buf) >= self.flush_tokens:
            self.flush()
        return added

    def flush(self) -> None:
        if not self._buf:
            return
        arr = np.asarray(self._buf, dtype=np.int64)
        cur_min = int(arr.min())
        cur_max = int(arr.max())
        if cur_min < 0 or cur_max >= self.vocab_size:
            raise ValueError(
                f"Token ID out of range for vocab_size={self.vocab_size}: "
                f"found [{cur_min}, {cur_max}] while writing {self.path}"
            )
        self.min_id = cur_min if self.min_id is None else min(self.min_id, cur_min)
        self.max_id = cur_max if self.max_id is None else max(self.max_id, cur_max)
        arr.astype(self.dtype, copy=False).tofile(self._fh)
        self.total_tokens += len(self._buf)
        self._buf.clear()

    def pending_tokens(self) -> int:
        return self.total_tokens + len(self._buf)

    def close(self) -> None:
        self.flush()
        self._fh.close()


# =============================================================================
# Tokenizer Adapters
# =============================================================================

class TokenizerAdapter:
    name: str
    vocab_size: int
    sep_token: int
    tokenizer_path: Optional[str] = None

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError


def _train_custom_fast_byte_bpe(texts: Iterable[str], vocab_size: int, save_path: Path) -> FastByteBPE:
    """Train a FastByteBPE for arbitrary vocab_size (>259) on provided texts."""
    if vocab_size <= 259:
        raise ValueError(f"local_bpe vocab_size must be > 259, got {vocab_size}")
    word_counts: Counter[tuple[int, ...]] = Counter()
    seen_bytes = 0
    max_train_bytes = 4_000_000
    for txt in texts:
        raw = txt.encode("utf-8", errors="replace")
        seen_bytes += len(raw)
        start = 0
        for i, ch in enumerate(raw):
            if ch in (10, 32, 40, 41, 58, 44, 46):
                if i > start:
                    word_counts[tuple(b + 3 for b in raw[start:i])] += 1
                word_counts[(ch + 3,)] += 1
                start = i + 1
        if start < len(raw):
            word_counts[tuple(b + 3 for b in raw[start:])] += 1
        if seen_bytes >= max_train_bytes:
            break

    words = dict(word_counts.most_common(12_000))
    n_merges = vocab_size - 259
    merges: list[tuple[int, int]] = []
    pair_counts: Counter[tuple[int, int]] = Counter()
    for seq, cnt in words.items():
        for j in range(len(seq) - 1):
            pair_counts[(seq[j], seq[j + 1])] += cnt

    while len(merges) < n_merges and pair_counts:
        best_pair, best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 2:
            break
        new_id = 259 + len(merges)
        merges.append(best_pair)
        a, b = best_pair
        new_words: dict[tuple[int, ...], int] = {}
        for seq, cnt in words.items():
            if a not in seq:
                new_words[seq] = cnt
                continue
            out: list[int] = []
            i = 0
            L = len(seq)
            changed = False
            while i < L:
                if i + 1 < L and seq[i] == a and seq[i + 1] == b:
                    out.append(new_id)
                    i += 2
                    changed = True
                else:
                    out.append(seq[i])
                    i += 1
            if changed:
                for j in range(len(seq) - 1):
                    pair_counts[(seq[j], seq[j + 1])] -= cnt
                for j in range(len(out) - 1):
                    pair_counts[(out[j], out[j + 1])] += cnt
                new_words[tuple(out)] = cnt
            else:
                new_words[seq] = cnt
        words = new_words
        del pair_counts[best_pair]

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps({"vocab_size": vocab_size, "merges": merges}))
    return FastByteBPE(merges, vocab_size=vocab_size)


class LocalBPEAdapter(TokenizerAdapter):
    def __init__(self, vocab_size: int, out_dir: Path, sample_texts_fn: Callable[[], Iterable[str]], tokenizer_path: Optional[str] = None):
        self.name = "local_bpe"
        self.vocab_size = vocab_size
        if tokenizer_path and Path(tokenizer_path).exists():
            data = json.loads(Path(tokenizer_path).read_text())
            self.tok = FastByteBPE([tuple(p) for p in data["merges"]], vocab_size=int(data["vocab_size"]))
            self.vocab_size = self.tok.vocab_size
            self.tokenizer_path = str(tokenizer_path)
        elif vocab_size == 4096:
            self.tok = FastByteBPE.train_or_load(4096)
            self.tokenizer_path = str(REPO_ROOT / "rung1/cache/py_bpe_4096.json")
        else:
            tok_file = out_dir / f"tokenizer_local_bpe_{vocab_size}.json"
            if tok_file.exists():
                data = json.loads(tok_file.read_text())
                self.tok = FastByteBPE([tuple(p) for p in data["merges"]], vocab_size=int(data["vocab_size"]))
            else:
                self.tok = _train_custom_fast_byte_bpe(sample_texts_fn(), vocab_size=vocab_size, save_path=tok_file)
            self.tokenizer_path = str(tok_file)
        self.sep_token = self.tok.bos_id

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text)


class TiktokenAdapter(TokenizerAdapter):
    """Wraps tiktoken (`gpt2` or `cl100k_base`) with optional lossless compact remap to fit uint16 / preset vocab."""

    def __init__(
        self,
        variant: str,
        vocab_size: int,
        out_dir: Path,
        sample_texts_fn: Callable[[], Iterable[str]],
        tokenizer_path: Optional[str] = None,
    ):
        try:
            import tiktoken  # type: ignore
        except ImportError as exc:
            raise ImportError(
                f"Tokenizer '{variant}' requires `tiktoken`. Install with: pip install tiktoken"
            ) from exc

        enc_name = "gpt2" if variant == "tiktoken_gpt2" else "cl100k_base"
        self.name = variant
        self.enc = tiktoken.get_encoding(enc_name)
        self.native_vocab = int(self.enc.n_vocab)
        self.vocab_size = vocab_size
        self._remap: Optional[dict[int, int]] = None

        if vocab_size >= self.native_vocab:
            self.sep_token = int(self.enc.eot_token)
            self.tokenizer_path = None
        else:
            # Lossless compact vocabulary: 0=PAD, 1=BOS, 2=EOS, 3..258=raw UTF-8 bytes, 259..V-1=top tiktoken IDs
            if vocab_size <= 259:
                raise ValueError(f"Compact tiktoken vocab_size must be > 259, got {vocab_size}")
            remap_file = Path(tokenizer_path) if tokenizer_path else (out_dir / f"tokenizer_{variant}_{vocab_size}_remap.json")
            if remap_file.exists():
                data = json.loads(remap_file.read_text())
                self._remap = {int(k): int(v) for k, v in data["id_map"].items()}
            else:
                counts: Counter[int] = Counter()
                seen_bytes = 0
                for txt in sample_texts_fn():
                    seen_bytes += len(txt.encode("utf-8", errors="replace"))
                    counts.update(self.enc.encode(txt, disallowed_special=()))
                    if seen_bytes >= 16_000_000:
                        break
                n_keep = vocab_size - 259
                top_ids = [tid for tid, _ in counts.most_common(n_keep)]
                self._remap = {tid: 259 + i for i, tid in enumerate(top_ids)}
                remap_file.parent.mkdir(parents=True, exist_ok=True)
                remap_file.write_text(
                    json.dumps(
                        {
                            "base_encoding": enc_name,
                            "vocab_size": vocab_size,
                            "byte_offset": 3,
                            "token_offset": 259,
                            "id_map": self._remap,
                        }
                    )
                )
            self.sep_token = 1  # BOS
            self.tokenizer_path = str(remap_file)

    def encode(self, text: str) -> list[int]:
        raw_ids = self.enc.encode(text, disallowed_special=())
        if self._remap is None:
            return raw_ids
        remap = self._remap
        out: list[int] = []
        decode_single = self.enc.decode_single_token_bytes
        for tid in raw_ids:
            mapped = remap.get(tid)
            if mapped is not None:
                out.append(mapped)
            else:
                # Lossless fallback to raw UTF-8 bytes in [3..258]
                for b in decode_single(tid):
                    out.append(b + 3)
        return out


class HFBPEAdapter(TokenizerAdapter):
    """Fast Rust `tokenizers` ByteLevel BPE (default 32,768 vocab)."""

    def __init__(
        self,
        vocab_size: int,
        out_dir: Path,
        sample_texts_fn: Callable[[], Iterable[str]],
        tokenizer_path: Optional[str] = None,
        train_mb: float = 32.0,
    ):
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Tokenizer 'hf_bpe' requires `tokenizers`. Install with: pip install tokenizers"
            ) from exc

        self.name = "hf_bpe"
        tok_file = Path(tokenizer_path) if tokenizer_path else (out_dir / f"tokenizer_hf_bpe_{vocab_size}.json")
        if tok_file.exists():
            self.tok = Tokenizer.from_file(str(tok_file))
            self.vocab_size = int(self.tok.get_vocab_size())
            self.tokenizer_path = str(tok_file)
        else:
            tok = Tokenizer(models.BPE())
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=2,
                special_tokens=["<|pad|>", "<|bos|>", "<|eos|>"],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )

            max_bytes = int(train_mb * 1024 * 1024)

            def _sample_iter() -> Iterator[str]:
                seen = 0
                for txt in sample_texts_fn():
                    seen += len(txt.encode("utf-8", errors="replace"))
                    yield txt
                    if seen >= max_bytes:
                        break

            tok.train_from_iterator(_sample_iter(), trainer=trainer)
            tok_file.parent.mkdir(parents=True, exist_ok=True)
            tok.save(str(tok_file))
            self.tok = tok
            self.vocab_size = int(tok.get_vocab_size())
            self.tokenizer_path = str(tok_file)

        eos = self.tok.token_to_id("<|eos|>")
        bos = self.tok.token_to_id("<|bos|>")
        self.sep_token = int(eos if eos is not None else (bos if bos is not None else 0))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids


def build_tokenizer(
    name: str,
    vocab_size: Optional[int],
    out_dir: Path,
    sample_texts_fn: Callable[[], Iterable[str]],
    tokenizer_path: Optional[str] = None,
    hf_bpe_train_mb: float = 32.0,
) -> TokenizerAdapter:
    if name == "local_bpe":
        vs = vocab_size if vocab_size is not None else 4096
        return LocalBPEAdapter(vs, out_dir, sample_texts_fn, tokenizer_path=tokenizer_path)
    if name == "tiktoken_gpt2":
        vs = vocab_size if vocab_size is not None else 50304
        return TiktokenAdapter("tiktoken_gpt2", vs, out_dir, sample_texts_fn, tokenizer_path=tokenizer_path)
    if name == "tiktoken_cl100k":
        vs = vocab_size if vocab_size is not None else 32768
        return TiktokenAdapter("tiktoken_cl100k", vs, out_dir, sample_texts_fn, tokenizer_path=tokenizer_path)
    if name == "hf_bpe":
        vs = vocab_size if vocab_size is not None else 32768
        return HFBPEAdapter(vs, out_dir, sample_texts_fn, tokenizer_path=tokenizer_path, train_mb=hf_bpe_train_mb)
    raise ValueError(f"Unknown tokenizer '{name}'")


# =============================================================================
# Source Collectors (Local & HuggingFace Streaming)
# =============================================================================

def collect_local_files(
    local_dir: Path,
    extensions: tuple[str, ...],
    val_ratio: float = 0.05,
    min_chars: int = 32,
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]], list[str], list[str]]:
    """Collect local code/markdown files with strict top-level directory/filename hash 95/5 holdout."""
    root = local_dir.resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"--local-dir does not exist or is not a directory: {local_dir}")

    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    grouped: dict[str, list[tuple[str, Path, int]]] = {}

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS or part.startswith(".") for part in rel.parts[:-1]):
            continue
        if p.suffix.lower() not in ext_set:
            continue
        size = p.stat().st_size
        if size < min_chars:
            continue
        group_key = rel.parts[0] if len(rel.parts) >= 2 else rel.name
        grouped.setdefault(group_key, []).append((rel.as_posix(), p, size))

    if len(grouped) < 2:
        # If everything lives inside a single top-level directory, split by filename hash instead
        flat_grouped: dict[str, list[tuple[str, Path, int]]] = {}
        for entries in grouped.values():
            for rel_str, p, size in entries:
                flat_grouped[rel_str] = [(rel_str, p, size)]
        grouped = flat_grouped

    if len(grouped) < 2:
        raise ValueError(
            f"Need at least 2 qualifying files/groups in {local_dir} to form leak-free train/val splits; found {len(grouped)}."
        )

    modulo = max(2, int(round(1.0 / max(val_ratio, 1e-4))))
    group_hashes = {g: _sha256_hex(g) for g in grouped}
    val_groups = {g for g, h in group_hashes.items() if int(h[:8], 16) % modulo == 0}

    # Deterministic fallback for small directories where modulo hash leaves val or train empty
    group_bytes = {g: sum(sz for _, _, sz in entries) for g, entries in grouped.items()}
    substantial = [g for g in grouped if group_bytes[g] >= 512]
    pool = substantial if len(substantial) >= 2 else list(grouped.keys())

    if not val_groups or len(val_groups) == len(grouped):
        ordered = sorted(pool, key=lambda g: (group_hashes[g], g))
        n_val = max(1, min(len(ordered) - 1, int(round(len(ordered) * val_ratio))))
        val_groups = set(ordered[:n_val])

    train_groups = sorted(g for g in grouped if g not in val_groups)
    val_groups_sorted = sorted(val_groups)

    train_files = [(rel_str, p) for g in train_groups for (rel_str, p, _) in grouped[g]]
    val_files = [(rel_str, p) for g in val_groups_sorted for (rel_str, p, _) in grouped[g]]
    return train_files, val_files, train_groups, val_groups_sorted


def _open_hf_stream(dataset: str, subset: Optional[str], split: str):
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Source 'hf' requires `datasets`. Install with: pip install datasets"
        ) from exc

    if subset:
        try:
            return load_dataset(dataset, subset, split=split, streaming=True)
        except Exception as err:
            # Many code datasets (e.g. bigcode/starcoderdata) use `data_dir=subset` instead of config name
            try:
                return load_dataset(dataset, data_dir=subset, split=split, streaming=True)
            except Exception:
                raise err
    return load_dataset(dataset, split=split, streaming=True)


def _extract_hf_text(row: dict, text_field: str) -> str:
    if text_field != "auto":
        val = row.get(text_field)
        return val if isinstance(val, str) else ""
    for f in TEXT_CANDIDATE_FIELDS:
        val = row.get(f)
        if isinstance(val, str) and val:
            return val
    return ""


def _extract_hf_group_key(row: dict, text: str) -> str:
    for f in REPO_GROUP_FIELDS:
        val = row.get(f)
        if val is not None and str(val).strip():
            return f"{f}:{val}"
    return f"prefix:{_sha256_hex(text[:512])}"


# =============================================================================
# Pipeline Runners & Verifier
# =============================================================================

def prepare_local(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extensions = tuple(e.strip() for e in args.extensions.split(",") if e.strip())

    t0 = time.perf_counter()
    train_files, val_files, train_groups, val_groups = collect_local_files(
        Path(args.local_dir),
        extensions=extensions,
        val_ratio=args.val_ratio,
        min_chars=args.min_chars,
    )

    def _sample_train_texts() -> Iterator[str]:
        for _, p in train_files:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if len(txt) >= args.min_chars:
                yield txt

    tok = build_tokenizer(
        name=args.tokenizer,
        vocab_size=args.vocab_size,
        out_dir=out_dir,
        sample_texts_fn=_sample_train_texts,
        tokenizer_path=args.tokenizer_path,
        hf_bpe_train_mb=args.hf_bpe_train_mb,
    )

    tr_writer = ChunkedBinWriter(out_dir / "train.bin", tok.vocab_size)
    va_writer = ChunkedBinWriter(out_dir / "val.bin", tok.vocab_size)
    used_train_files: list[str] = []
    used_val_files: list[str] = []

    max_train = int(args.max_tokens * (1.0 - args.val_ratio)) if args.max_tokens else None
    max_val = int(args.max_tokens * args.val_ratio) if args.max_tokens else None

    try:
        for rel_str, p in train_files:
            if max_train is not None and tr_writer.pending_tokens() >= max_train:
                break
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if len(txt) < args.min_chars:
                continue
            ids = tok.encode(txt)
            if not ids:
                continue
            tr_writer.add_doc(ids, len(txt.encode("utf-8", errors="replace")), sep_token=tok.sep_token)
            used_train_files.append(rel_str)

        for rel_str, p in val_files:
            if max_val is not None and va_writer.pending_tokens() >= max_val:
                break
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if len(txt) < args.min_chars:
                continue
            ids = tok.encode(txt)
            if not ids:
                continue
            va_writer.add_doc(ids, len(txt.encode("utf-8", errors="replace")), sep_token=tok.sep_token)
            used_val_files.append(rel_str)
    finally:
        tr_writer.close()
        va_writer.close()

    if tr_writer.total_tokens == 0 or va_writer.total_tokens == 0:
        raise RuntimeError(
            f"Empty split produced (train_tokens={tr_writer.total_tokens}, val_tokens={va_writer.total_tokens})."
        )

    val_bpt = va_writer.total_bytes / max(va_writer.total_tokens, 1)
    tr_bpt = tr_writer.total_bytes / max(tr_writer.total_tokens, 1)
    wall_s = time.perf_counter() - t0

    meta = {
        "vocab_size": tok.vocab_size,
        "dtype": str(_dtype_for_vocab(tok.vocab_size)),
        "train_tokens": tr_writer.total_tokens,
        "val_tokens": va_writer.total_tokens,
        "train_bytes": tr_writer.total_bytes,
        "val_bytes": va_writer.total_bytes,
        "bytes_per_tok": round(val_bpt, 6),
        "train_bytes_per_tok": round(tr_bpt, 6),
        "tokenizer": tok.name,
        "tokenizer_path": tok.tokenizer_path,
        "sep_token": tok.sep_token,
        "source": "local",
        "source_details": {
            "local_dir": str(Path(args.local_dir).resolve()),
            "extensions": list(extensions),
            "val_ratio": args.val_ratio,
        },
        "split_method": "sha256_top_level_group_95_5",
        "train_docs": tr_writer.total_docs,
        "val_docs": va_writer.total_docs,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "train_files": used_train_files,
        "val_files": used_val_files,
        "train_bin": "train.bin",
        "val_bin": "val.bin",
        "prep_wall_s": round(wall_s, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[prepare_data] local -> {out_dir} | vocab={tok.vocab_size} ({meta['dtype']}) | "
        f"train={tr_writer.total_tokens:,} tok ({tr_writer.total_docs} files) | "
        f"val={va_writer.total_tokens:,} tok ({va_writer.total_docs} files) | "
        f"bytes/tok={val_bpt:.3f} | {wall_s:.2f}s"
    )
    return meta


def prepare_hf(args: argparse.Namespace) -> dict:
    if not args.dataset:
        raise ValueError("--dataset is required when --source hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_tokens = args.max_tokens if args.max_tokens is not None else 100_000_000
    target_val = max(16_384, int(round(max_tokens * args.val_ratio)))
    if args.max_val_tokens is not None:
        target_val = min(target_val, args.max_val_tokens)
    target_train = max(16_384, max_tokens - target_val)
    modulo = max(2, int(round(1.0 / max(args.val_ratio, 1e-4))))

    t0 = time.perf_counter()

    def _sample_train_texts() -> Iterator[str]:
        ds = _open_hf_stream(args.dataset, args.subset, args.hf_split)
        for row in ds:
            txt = _extract_hf_text(row, args.text_field)
            if len(txt) < args.min_chars:
                continue
            gkey = _extract_hf_group_key(row, txt)
            if int(_sha256_hex(gkey)[:8], 16) % modulo == 0:
                continue  # Strictly exclude held-out val docs from tokenizer fitting!
            yield txt

    tok = build_tokenizer(
        name=args.tokenizer,
        vocab_size=args.vocab_size,
        out_dir=out_dir,
        sample_texts_fn=_sample_train_texts,
        tokenizer_path=args.tokenizer_path,
        hf_bpe_train_mb=args.hf_bpe_train_mb,
    )

    tr_writer = ChunkedBinWriter(out_dir / "train.bin", tok.vocab_size)
    va_writer = ChunkedBinWriter(out_dir / "val.bin", tok.vocab_size)
    # Deterministic streaming hash buckets guarantee zero group overlap by construction
    train_buckets_seen: set[int] = set()
    val_buckets_seen: set[int] = set()
    last_log_t = time.perf_counter()

    try:
        ds = _open_hf_stream(args.dataset, args.subset, args.hf_split)
        for row in ds:
            tr_done = tr_writer.pending_tokens() >= target_train
            va_done = va_writer.pending_tokens() >= target_val
            if tr_done and va_done:
                break

            txt = _extract_hf_text(row, args.text_field)
            if len(txt) < args.min_chars:
                continue

            gkey = _extract_hf_group_key(row, txt)
            bucket = int(_sha256_hex(gkey)[:8], 16) % modulo
            is_val = bucket == 0

            if is_val and va_done:
                continue
            if (not is_val) and tr_done:
                continue

            ids = tok.encode(txt)
            if not ids:
                continue
            raw_bytes = len(txt.encode("utf-8", errors="replace"))
            if is_val:
                va_writer.add_doc(ids, raw_bytes, sep_token=tok.sep_token)
                val_buckets_seen.add(bucket)
            else:
                tr_writer.add_doc(ids, raw_bytes, sep_token=tok.sep_token)
                train_buckets_seen.add(bucket)

            now = time.perf_counter()
            if now - last_log_t >= 10.0:
                tot = tr_writer.pending_tokens() + va_writer.pending_tokens()
                rate = tot / max(now - t0, 1e-3)
                print(
                    f"  [hf-stream] train={tr_writer.pending_tokens()/1e6:7.2f}M / {target_train/1e6:.2f}M | "
                    f"val={va_writer.pending_tokens()/1e6:6.2f}M / {target_val/1e6:.2f}M | {rate/1e3:6.1f}k tok/s",
                    flush=True,
                )
                last_log_t = now
    finally:
        tr_writer.close()
        va_writer.close()

    if tr_writer.total_tokens == 0 or va_writer.total_tokens == 0:
        raise RuntimeError(
            f"Empty split produced from HF stream (train_tokens={tr_writer.total_tokens}, val_tokens={va_writer.total_tokens})."
        )

    val_bpt = va_writer.total_bytes / max(va_writer.total_tokens, 1)
    tr_bpt = tr_writer.total_bytes / max(tr_writer.total_tokens, 1)
    wall_s = time.perf_counter() - t0

    meta = {
        "vocab_size": tok.vocab_size,
        "dtype": str(_dtype_for_vocab(tok.vocab_size)),
        "train_tokens": tr_writer.total_tokens,
        "val_tokens": va_writer.total_tokens,
        "train_bytes": tr_writer.total_bytes,
        "val_bytes": va_writer.total_bytes,
        "bytes_per_tok": round(val_bpt, 6),
        "train_bytes_per_tok": round(tr_bpt, 6),
        "tokenizer": tok.name,
        "tokenizer_path": tok.tokenizer_path,
        "sep_token": tok.sep_token,
        "source": "hf",
        "source_details": {
            "dataset": args.dataset,
            "subset": args.subset,
            "split": args.hf_split,
            "text_field": args.text_field,
            "max_tokens": max_tokens,
            "val_ratio": args.val_ratio,
        },
        "split_method": f"sha256_repo_or_prefix_mod_{modulo}",
        "train_docs": tr_writer.total_docs,
        "val_docs": va_writer.total_docs,
        "train_hash_buckets": sorted(train_buckets_seen),
        "val_hash_buckets": sorted(val_buckets_seen),
        "train_bin": "train.bin",
        "val_bin": "val.bin",
        "prep_wall_s": round(wall_s, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[prepare_data] hf ({args.dataset}) -> {out_dir} | vocab={tok.vocab_size} ({meta['dtype']}) | "
        f"train={tr_writer.total_tokens:,} tok ({tr_writer.total_docs:,} docs) | "
        f"val={va_writer.total_tokens:,} tok ({va_writer.total_docs:,} docs) | "
        f"bytes/tok={val_bpt:.3f} | {wall_s:.2f}s"
    )
    return meta


def verify_dataset(out_dir: Path) -> dict:
    """Verify binary memmaps, token ID ranges [0, vocab_size), non-empty splits, and zero overlap."""
    meta_path = out_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta.json in {out_dir}")
    meta = json.loads(meta_path.read_text())

    vocab_size = int(meta["vocab_size"])
    expected_dtype = _dtype_for_vocab(vocab_size)
    if meta.get("dtype") and np.dtype(meta["dtype"]) != expected_dtype:
        raise AssertionError(f"dtype mismatch: meta has {meta['dtype']}, expected {expected_dtype}")

    bpt = float(meta["bytes_per_tok"])
    if not (math.isfinite(bpt) and bpt > 0.0):
        raise AssertionError(f"Invalid bytes_per_tok={bpt}")

    split_stats: dict[str, dict] = {}
    for split_name, key_bin, key_toks in [
        ("train", "train_bin", "train_tokens"),
        ("val", "val_bin", "val_tokens"),
    ]:
        bin_path = out_dir / meta.get(key_bin, f"{split_name}.bin")
        if not bin_path.exists():
            raise FileNotFoundError(f"Missing {bin_path}")
        expected_toks = int(meta[key_toks])
        if expected_toks <= 0:
            raise AssertionError(f"{split_name} split is empty (expected_toks={expected_toks})")

        file_bytes = bin_path.stat().st_size
        expected_bytes = expected_toks * expected_dtype.itemsize
        if file_bytes != expected_bytes:
            raise AssertionError(
                f"{bin_path} size mismatch: {file_bytes} bytes on disk vs {expected_bytes} expected "
                f"({expected_toks} * {expected_dtype.itemsize})"
            )

        mm = np.memmap(bin_path, dtype=expected_dtype, mode="r")
        if len(mm) != expected_toks:
            raise AssertionError(f"{bin_path} length {len(mm)} != meta {expected_toks}")

        min_id = vocab_size
        max_id = -1
        chunk = 10_000_000
        for start in range(0, len(mm), chunk):
            sl = mm[start : start + chunk]
            c_min = int(sl.min())
            c_max = int(sl.max())
            if c_min < min_id:
                min_id = c_min
            if c_max > max_id:
                max_id = c_max
        if min_id < 0 or max_id >= vocab_size:
            raise AssertionError(
                f"{split_name}.bin token out of range [0, {vocab_size}): found [{min_id}, {max_id}]"
            )
        split_stats[split_name] = {
            "tokens": len(mm),
            "file_bytes": file_bytes,
            "min_id": min_id,
            "max_id": max_id,
        }

    # Zero-overlap checks
    file_overlap = set(meta.get("train_files", [])) & set(meta.get("val_files", []))
    if file_overlap:
        raise AssertionError(f"Train/val file overlap detected ({len(file_overlap)} files): {sorted(file_overlap)[:5]}")

    group_overlap = set(meta.get("train_groups", [])) & set(meta.get("val_groups", []))
    if group_overlap:
        raise AssertionError(f"Train/val group overlap detected ({len(group_overlap)} groups): {sorted(group_overlap)[:5]}")

    bucket_overlap = set(meta.get("train_hash_buckets", [])) & set(meta.get("val_hash_buckets", []))
    if bucket_overlap:
        raise AssertionError(f"Train/val hash-bucket overlap detected: {sorted(bucket_overlap)}")

    report = {
        "status": "PASS",
        "out_dir": str(out_dir),
        "vocab_size": vocab_size,
        "dtype": str(expected_dtype),
        "bytes_per_tok": bpt,
        "splits": split_stats,
        "file_overlap": 0,
        "group_overlap": 0,
        "bucket_overlap": 0,
    }
    print(
        f"[verify] PASS {out_dir} | vocab={vocab_size} ({expected_dtype}) | "
        f"train={split_stats['train']['tokens']:,} tok [{split_stats['train']['min_id']}..{split_stats['train']['max_id']}] | "
        f"val={split_stats['val']['tokens']:,} tok [{split_stats['val']['min_id']}..{split_stats['val']['max_id']}] | "
        f"overlap=0 | bytes/tok={bpt:.4f}"
    )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rung-2 Zero-Waste Data Preparation & Verification Pipeline")
    p.add_argument("--source", choices=["local", "hf"], default=None, help="Data source mode (omit with --verify for verify-only)")
    p.add_argument("--local-dir", default=None, help="Directory to scan recursively when --source local")
    p.add_argument("--extensions", default=",".join(DEFAULT_EXTENSIONS), help="Comma-separated file extensions for local mode")
    p.add_argument("--dataset", default=None, help="HuggingFace dataset name when --source hf")
    p.add_argument("--subset", default=None, help="Optional HF dataset config/subset or data_dir (e.g. 'python' or 'sample-10BT')")
    p.add_argument("--hf-split", default="train", help="HuggingFace split name (default: train)")
    p.add_argument("--text-field", default="auto", help="Text column name in HF dataset (default: auto)")
    p.add_argument("--max-tokens", type=int, default=None, help="Max total tokens to collect (default: unlimited for local, 100M for hf)")
    p.add_argument("--max-val-tokens", type=int, default=None, help="Optional cap on held-out val tokens for HF streaming")
    p.add_argument("--val-ratio", type=float, default=0.05, help="Held-out validation fraction (default: 0.05)")
    p.add_argument("--min-chars", type=int, default=32, help="Minimum document character length (default: 32)")
    p.add_argument(
        "--tokenizer",
        choices=["local_bpe", "tiktoken_gpt2", "tiktoken_cl100k", "hf_bpe"],
        default="local_bpe",
        help="Tokenizer backend",
    )
    p.add_argument("--vocab-size", type=int, default=None, help="Vocabulary size (defaults: local_bpe=4096, hf_bpe=32768, tiktoken_gpt2=50304, tiktoken_cl100k=32768)")
    p.add_argument("--tokenizer-path", default=None, help="Optional path to load/save custom tokenizer JSON")
    p.add_argument("--hf-bpe-train-mb", type=float, default=32.0, help="Training sample size in MB when fitting hf_bpe")
    p.add_argument("--out-dir", required=True, help="Output directory for train.bin, val.bin, and meta.json")
    p.add_argument("--verify", action="store_true", help="Verify generated (or existing) dataset splits, token ranges, and zero overlap")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.source == "local":
        if not args.local_dir:
            raise ValueError("--local-dir is required when --source local")
        prepare_local(args)
    elif args.source == "hf":
        prepare_hf(args)
    elif not args.verify:
        raise ValueError("Specify --source {local,hf} and/or --verify")

    if args.verify:
        verify_dataset(Path(args.out_dir))


if __name__ == "__main__":
    main()
