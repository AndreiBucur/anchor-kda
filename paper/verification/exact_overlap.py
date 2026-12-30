"""Single-pass exact overlap scan for the local reference archive.

Requires a C compiler (cc on Linux/macOS). Only the query index and matches
are held in memory. The reference can be a read-only uint16 memmap.
"""

from __future__ import annotations

import ctypes as ct
import functools
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np


@functools.cache
def _scanner():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "overlap.so"
        opt = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(
            ["cc", opt, "-fPIC", "-O3", str(Path(__file__).with_suffix(".c")), "-o", str(lib)],
            check=True,
        )
        scan = ct.CDLL(str(lib)).scan
        scan.argtypes = [ct.c_void_p, ct.c_int32, ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_void_p]
        scan.restype = ct.c_int
        return scan


def _tokens(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "iu":
        raise ValueError("Expected a flat array of integer token IDs")
    if x.dtype != np.uint16 and x.size and (x.min() < 0 or x.max() > 65535):
        raise ValueError("Token IDs must fit uint16")
    return np.require(x, dtype=np.uint16, requirements=["C", "A"])


def match_offsets(train: np.ndarray, rows: Sequence[np.ndarray], width: int = 129) -> list[np.ndarray]:
    """Earliest reference offset (-1 if absent) for each valid start in each row."""
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("Window width must be a positive integer")
    train = _tokens(train)
    rows = [_tokens(row) for row in rows]
    size = sum(map(len, rows))
    if max(train.size, size) >= 2**31:
        raise ValueError("Expected fewer than 2^31 tokens per array")
    hits = np.full(size, -1, dtype=np.int32)
    if train.size >= width and any(len(row) >= width for row in rows):
        query = np.concatenate(rows)
        if _scanner()(train.ctypes.data, train.size, query.ctypes.data, size, width, hits.ctypes.data):
            raise MemoryError("Unable to allocate exact overlap index")
    # Discard starts that straddle two query rows.
    result = []
    offset = 0
    for row in rows:
        result.append(hits[offset : offset + max(0, len(row) - width + 1)])
        offset += len(row)
    return result
