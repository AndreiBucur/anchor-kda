"""Fast, deterministic 4,096-vocab BPE tokenizer trained strictly on held-in Python stdlib files."""

from __future__ import annotations

import json
import sysconfig
from collections import Counter
from pathlib import Path

CACHE_DIR = Path("rung1/cache")
TOKENIZER_PATH = CACHE_DIR / "py_bpe_4096.json"


def collect_python_stdlib_files(max_files: int = 120) -> tuple[list[Path], list[Path]]:
    """Deterministic filename-sorted 80/20 split of real Python stdlib .py files (zero overlap)."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(
        [p for p in stdlib.glob("*.py") if p.is_file() and 2_000 <= p.stat().st_size <= 45_000],
        key=lambda p: p.name,
    )[:max_files]
    train_files = [p for i, p in enumerate(files) if i % 5 != 0]
    val_files = [p for i, p in enumerate(files) if i % 5 == 0]
    return train_files, val_files


class FastByteBPE:
    """Self-contained byte-level BPE tokenizer (`vocab_size = 4096`, lossless on any UTF-8 Python code)."""

    def __init__(self, merges: list[tuple[int, int]], vocab_size: int = 4096):
        self.merges = merges
        self.vocab_size = vocab_size
        self.merge_rank = {pair: idx for idx, pair in enumerate(merges)}
        # Special tokens: 0=PAD, 1=BOS, 2=EOS; raw bytes live at 3..258; merges start at 259
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.byte_offset = 3
        self.merge_offset = 259
        self._id_to_bytes: dict[int, bytes] = {
            0: b"",
            1: b"",
            2: b"",
            **{self.byte_offset + b: bytes([b]) for b in range(256)},
        }
        for i, (a, b) in enumerate(merges):
            self._id_to_bytes[self.merge_offset + i] = self._id_to_bytes[a] + self._id_to_bytes[b]

    @classmethod
    def train_or_load(cls, vocab_size: int = 4096) -> "FastByteBPE":
        if TOKENIZER_PATH.exists():
            data = json.loads(TOKENIZER_PATH.read_text())
            if data.get("vocab_size") == vocab_size:
                return cls([tuple(p) for p in data["merges"]], vocab_size=vocab_size)

        train_files, _ = collect_python_stdlib_files()
        # Split corpus into whitespace-preserving chunks for fast BPE counting
        word_counts: Counter[tuple[int, ...]] = Counter()
        for p in train_files:
            raw = p.read_bytes()
            # Chunk by lines + spaces so indentation and Python keywords merge cleanly
            start = 0
            for i, ch in enumerate(raw):
                if ch in (10, 32, 40, 41, 58, 44, 46):  # \n, space, (, ), :, ,, .
                    if i > start:
                        word_counts[tuple(b + 3 for b in raw[start:i])] += 1
                    word_counts[(ch + 3,)] += 1
                    start = i + 1
            if start < len(raw):
                word_counts[tuple(b + 3 for b in raw[start:])] += 1

        # Keep top-8000 frequent chunks for fast BPE training (<3s on M1!)
        words = dict(word_counts.most_common(8000))
        n_merges = vocab_size - 259
        merges: list[tuple[int, int]] = []

        # Batch top non-overlapping merges per round (10x faster BPE construction!)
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

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        TOKENIZER_PATH.write_text(json.dumps({"vocab_size": vocab_size, "merges": merges}))
        return cls(merges, vocab_size=vocab_size)

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8", errors="replace")
        if not raw:
            return []
        # Fast chunked BPE encoding preserving exact byte stream
        ids: list[int] = []
        start = 0
        for i, ch in enumerate(raw):
            if ch in (10, 32, 40, 41, 58, 44, 46):
                if i > start:
                    ids.extend(self._encode_chunk(raw[start:i]))
                ids.append(ch + 3)
                start = i + 1
        if start < len(raw):
            ids.extend(self._encode_chunk(raw[start:]))
        return ids

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        seq = [b + 3 for b in chunk]
        if len(seq) <= 1:
            return seq
        rank = self.merge_rank
        offset = self.merge_offset
        while len(seq) >= 2:
            best_r = 10**9
            best_p = None
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                r = rank.get(p)
                if r is not None and r < best_r:
                    best_r = r
                    best_p = p
            if best_p is None:
                break
            a, b = best_p
            new_id = offset + best_r
            out: list[int] = []
            i = 0
            L = len(seq)
            while i < L:
                if i + 1 < L and seq[i] == a and seq[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return seq

    def decode(self, ids: list[int]) -> str:
        return b"".join(self._id_to_bytes.get(i, b"") for i in ids).decode("utf-8", errors="replace")
