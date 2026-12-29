"""Model presets, checkpoint construction and token sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from anchor_kda.core import ArchConfig, BaseArchitecture
from anchor_kda.kda import DeepSeekMLA, KimiKDAHybrid
from anchor_kda.layers import NEXUS7KDA
from anchor_kda.peers import AnchorGDNHybrid, QwenGDNHybrid, TransformerPP

PRESETS = {
    "dryrun": {
        "vocab_size": 4096,
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "d_k": 24,
        "d_v": 32,
        "chunk_size": 32,
    },
    "15m": {
        "vocab_size": 16384,
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 6,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
    "20m": {
        "vocab_size": 50304,
        "d_model": 256,
        "n_layers": 8,
        "n_heads": 4,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
    "50m": {
        "vocab_size": 32768,
        "d_model": 512,
        "n_layers": 12,
        "n_heads": 8,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
    "90m": {
        "vocab_size": 32768,
        "d_model": 768,
        "n_layers": 12,
        "n_heads": 12,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
    "125m": {
        "vocab_size": 32768,
        "d_model": 768,
        "n_layers": 16,
        "n_heads": 12,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
    "150m": {
        "vocab_size": 50304,
        "d_model": 768,
        "n_layers": 16,
        "n_heads": 12,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
}


def build_arch(
    arch: str,
    preset_cfg: dict,
    seed: int,
    extra_overrides: Optional[dict[str, Any]] = None,
) -> BaseArchitecture:
    extra: dict[str, Any] = {
        "n_layers": preset_cfg["n_layers"],
        "n_heads": preset_cfg["n_heads"],
        "d_k": preset_cfg["d_k"],
        "d_v": preset_cfg["d_v"],
        "chunk_size": preset_cfg["chunk_size"],
        "use_latch": arch == "nexus",
        "use_torus": False,
        "k_blend_bias_init": -1.2,
        "use_kda_latch": True,
        "use_v_resid": True,
        "use_novelty": True,
        "use_conv4": True,
        "name": f"{arch}_{preset_cfg['d_model']}d_{preset_cfg['n_layers']}L",
    }
    if extra_overrides:
        extra.update(extra_overrides)

    cfg = ArchConfig(
        vocab_size=preset_cfg["vocab_size"],
        d_model=preset_cfg["d_model"],
        max_params=500_000_000,
        seed=seed,
        extra=extra,
    )
    if arch in ("transformer", "tf_pp"):
        return TransformerPP(cfg)
    if arch == "transformer_rope":
        cfg.extra["use_rope"] = True
        return TransformerPP(cfg)
    if arch == "qwen_gdn":
        return QwenGDNHybrid(cfg)
    if arch == "anchor_gdn":
        return AnchorGDNHybrid(cfg)
    if arch == "nexus7_kda":
        return NEXUS7KDA(cfg)
    if arch == "kda":
        return KimiKDAHybrid(cfg)
    if arch == "mla":
        return DeepSeekMLA(cfg)
    raise ValueError(f"Unknown architecture {arch!r}")


class MemmapTokenStream:
    """Zero-RAM-overhead uint16/int32 memmap token loader (or synthetic fallback for --dry-run)."""

    def __init__(self, path: Optional[str], vocab_size: int, fallback_len: int = 200_000):
        self.vocab_size = vocab_size
        if path is not None:
            p = Path(path)
            if p.suffix == ".pt":
                d = torch.load(p, weights_only=True)
                self.arr = (d["train"] if "train" in d else d).numpy()
            else:
                dtype = np.uint16 if vocab_size <= 65535 else np.int32
                self.arr = np.memmap(p, dtype=dtype, mode="r")
        else:
            rng = np.random.default_rng(42)
            self.arr = rng.integers(1, vocab_size, size=fallback_len, dtype=np.int32)

    def sample_batch(
        self, bs: int, seq_len: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.arr) - seq_len - 2
        starts = rng.integers(0, max_start, size=bs)
        x = np.stack([self.arr[s : s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.arr[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)
