"""Paper model presets and checkpoint-compatible factories."""

from __future__ import annotations

from typing import Any, Optional

import torch

from anchor_kda.core import ArchConfig
from anchor_kda.decode import FastKDADecoder
from anchor_kda.kda import KimiKDAHybrid
from anchor_kda.layers import NEXUS7KDA, LogNMLABlock, NEXUS7KDABlock
from anchor_kda.peers import (
    AnchorGDNHybrid,
    GatedAttnBlock,
    QwenGDNBlock,
    QwenGDNHybrid,
)

PAPER_PRESETS: dict[str, dict[str, int]] = {
    "20m": {
        "vocab_size": 50304,
        "d_model": 256,
        "n_layers": 8,
        "n_heads": 4,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
    "68m": {
        "vocab_size": 50304,
        "d_model": 512,
        "n_layers": 12,
        "n_heads": 8,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
    "164m": {
        "vocab_size": 50304,
        "d_model": 768,
        "n_layers": 16,
        "n_heads": 12,
        "d_k": 64,
        "d_v": 64,
        "chunk_size": 64,
    },
}


class AnchorKDA(NEXUS7KDA):
    """Earlier bundled AnchorKDA (3:1 KDA + NoPE MLA with gated v_0, Log-N scaling, beta in (0,2))."""

    def __init__(self, cfg: ArchConfig):
        extra = dict(cfg.extra)
        extra.setdefault("use_gated_v0", True)
        extra.setdefault("use_logn_mla", True)
        extra.setdefault("use_householder", True)
        extra.setdefault("logn_ref_len", 1024)
        extra.setdefault("use_novelty", False)
        extra.setdefault("use_novelty_alpha", False)
        extra.setdefault("use_x0_skip", False)
        extra.setdefault("name", "AnchorKDA (3:1)")
        super().__init__(
            ArchConfig(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                max_params=cfg.max_params,
                seed=cfg.seed,
                extra=extra,
            )
        )

    def forward(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        """Standard PyTorch forward alias delegating to `forward_sequence`."""
        return self.forward_sequence(tokens, state=state, feedback=feedback)


class AnchorGDN(AnchorGDNHybrid):
    """Exact paper AnchorGDN (3:1 Qwen-style GDN + NoPE Gated Attn with Anchor upgrades)."""

    def __init__(self, cfg: ArchConfig):
        extra = dict(cfg.extra)
        extra.setdefault("use_gated_v0", True)
        extra.setdefault("use_logn_attn", True)
        extra.setdefault("use_householder", True)
        extra.setdefault("logn_ref_len", 1024)
        extra.setdefault("name", "AnchorGDN (3:1)")
        super().__init__(
            ArchConfig(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                max_params=cfg.max_params,
                seed=cfg.seed,
                extra=extra,
            )
        )

    def forward(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        """Standard PyTorch forward alias delegating to `forward_sequence`."""
        return self.forward_sequence(tokens, state=state, feedback=feedback)


def _resolve_preset(
    scale: str,
    *,
    chunk_size: int,
    logn_ref_len: int,
    overrides: Optional[dict[str, Any]],
) -> tuple[int, int, int, dict[str, Any]]:
    if scale not in PAPER_PRESETS:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {sorted(PAPER_PRESETS)}")
    spec = dict(PAPER_PRESETS[scale])
    extra: dict[str, Any] = {
        "n_layers": spec["n_layers"],
        "n_heads": spec["n_heads"],
        "d_k": spec["d_k"],
        "d_v": spec["d_v"],
        "kda_chunk_size": chunk_size,
        "logn_ref_len": logn_ref_len,
    }
    vocab_size = spec["vocab_size"]
    d_model = spec["d_model"]
    max_params = 500_000_000
    if overrides:
        ov = dict(overrides)
        if "vocab_size" in ov:
            vocab_size = int(ov.pop("vocab_size"))
        if "d_model" in ov:
            d_model = int(ov.pop("d_model"))
        if "max_params" in ov:
            max_params = int(ov.pop("max_params"))
        extra.update(ov)
    return vocab_size, d_model, max_params, extra


def create_anchor_kda(
    scale: str = "68m",
    *,
    seed: int = 42,
    chunk_size: int = 64,
    logn_ref_len: int = 1024,
    fixed_logn: bool = False,
    overrides: Optional[dict[str, Any]] = None,
) -> AnchorKDA:
    """Build AnchorKDA. fixed_logn replaces the MLA temperature at inference.

    Match use_logn_mla to the training configuration for strict weight loading.
    The fixed rule adds no parameters and applies beyond logn_ref_len only.
    """
    vocab_size, d_model, max_params, extra = _resolve_preset(
        scale, chunk_size=chunk_size, logn_ref_len=logn_ref_len, overrides=overrides
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AnchorKDA(
            ArchConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                max_params=max_params,
                seed=seed,
                extra=extra,
            )
        )
    if fixed_logn:
        if extra["logn_ref_len"] <= 0:
            raise ValueError("fixed_logn requires a positive logn_ref_len")
        for kind, block in zip(model.block_types, model.blocks):
            if kind == "mla":
                block.fixed_logn = True
    return model


def create_anchor_gdn(
    scale: str = "68m",
    *,
    seed: int = 42,
    chunk_size: int = 64,
    logn_ref_len: int = 1024,
    overrides: Optional[dict[str, Any]] = None,
) -> AnchorGDN:
    """Instantiate a paper-matched AnchorGDN model (`scale` in {'20m', '68m', '164m'})."""
    vocab_size, d_model, max_params, extra = _resolve_preset(
        scale, chunk_size=chunk_size, logn_ref_len=logn_ref_len, overrides=overrides
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return AnchorGDN(
            ArchConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                max_params=max_params,
                seed=seed,
                extra=extra,
            )
        )


__all__ = [
    "ArchConfig",
    "AnchorKDA",
    "AnchorGDN",
    "KimiKDAHybrid",
    "NEXUS7KDABlock",
    "LogNMLABlock",
    "QwenGDNBlock",
    "GatedAttnBlock",
    "QwenGDNHybrid",
    "PAPER_PRESETS",
    "create_model",
    "create_anchor_kda",
    "create_anchor_gdn",
    "FastKDADecoder",
]


def create_model(size: str = "68m", variant: str = "signed", seed: int = 42) -> AnchorKDA:
    """Build a random model with the matched study's shared Kimi initialization.

    Only the 68m setting was used in the main three-seed comparison. The
    original bundled checkpoint factories remain available separately.
    """
    gates = {
        "baseline": "signed",
        "signed": "signed",
        "detached": "signed",
        "convex": "convex",
        "static": "static",
        "nonnegative": "half_tanh",
    }
    if variant not in gates:
        raise ValueError(f"Unknown variant {variant!r}. Choose from {tuple(gates)}")
    vocab, width, budget, extra = _resolve_preset(
        size, chunk_size=64, logn_ref_len=1024, overrides=None
    )
    cfg = ArchConfig(vocab, width, budget, seed, extra)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        shared = KimiKDAHybrid(cfg).state_dict()
        model = create_anchor_kda(
            size,
            seed=seed,
            overrides={
                "use_logn_mla": False,
                "use_householder": False,
                "use_gated_v0": variant != "baseline",
                "gate_kind": gates[variant],
                "detach_v0": variant == "detached",
                "name": f"AnchorKDA {variant}",
            },
        )
    missing, unexpected = model.load_state_dict(shared, strict=False)
    if unexpected or any("gates_proj_v0" not in k and "static_gate" not in k for k in missing):
        raise RuntimeError(f"Shared weight mismatch: {missing}, {unexpected}")
    return model
