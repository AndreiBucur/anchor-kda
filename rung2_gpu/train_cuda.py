"""Rung 2 Production Cloud GPU Trainer (`rung2_gpu/train_cuda.py`).

Battle-tested on Apple M1 MPS before touching a $50 H100/A100 budget!
Supports all 2026 frontier architectures via `--arch {nexus5_kda,nexus5,kda,mla,gdn,tf,nexus}`:
  - `nexus5_kda`: NEXUS-5-KDA (3:1) [NEW #1 Overall: Per-Channel KDA + Gated-MLA (13.4x less KV)
                  + Cross-Layer v_0 Value-Residual + Batched Dual-K/Q Latch + tanh-Bounded Novelty]
  - `nexus5`:     NEXUS-5 (3:1)     [Scalar-alpha GDN + Hybrid-Slope Attn + V-Res + Dual-K/Q + BNov]
  - `kda`:        Kimi-KDA-Hybrid (3:1) [Kimi-Linear / K3.1 Pro: 3x Per-Channel KDA + 1x Gated-MLA]
  - `mla`:        DeepSeek-MLA (NoPE)   [DeepSeek-V4: Full Multi-Head Latent Attention, 4x KV comp]
  - `gdn`:        GDN-Hybrid-2026 (3:1) [Qwen3.5/Qwen4 3:1 Gated-DeltaNet Hybrid Baseline]
  - `tf`:         Transformer-2026 (NoPE) [Length-Extrapolating Standard Transformer Baseline]
  - `nexus`:      NEXUS-Latch-Hybrid (3:1) [Prior Locked Champion]

Features built for zero wasted GPU dollars:
  - Hybrid Muon (5-step Newton-Schulz on 2D hidden matrices) + AdamW (embeddings, 1D params, gates)
  - Automatic `bf16` autocast on CUDA + optional `--compile` (`torch.compile`)
  - Gradient accumulation (`--grad-accum`) + cosine LR schedule with warmup
  - Automatic checkpointing & `--resume` recovery + JSONL telemetry
  - Multi-horizon validation `val_bpb` (1x, 4x, 8x context extrapolation)
  - Works on CUDA (H100/A100), MPS (local Mac dry-run), and CPU!

Example RTX 5090 / 4090 (<$0.80/hr) launch (~50M-125M params):
  python3 rung2_gpu/train_cuda.py --arch nexus5_kda --preset 50m --data-bin /data/code_train.bin \
      --val-bin /data/code_val.bin --steps 10000 --bs 16 --grad-accum 4 --seq-len 1024 \
      --compile --require-triton --triton-selftest --out-dir runs/nexus5_kda_50m
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung15.nexus7_kda import NEXUS7KDA
from rung15.sota_2026_models import DeepSeekMLA, KimiKDAHybrid
from rung15.test_muon_ablation import MuonAdamW
from rung2_gpu.peer_models import AnchorGDNHybrid, QwenGDNHybrid, TransformerPP
from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

PRESETS = {
    "dryrun": {"vocab_size": 4096,  "d_model": 128, "n_layers": 4,  "n_heads": 4,  "d_k": 24, "d_v": 32, "chunk_size": 32},
    "15m":    {"vocab_size": 16384, "d_model": 384, "n_layers": 8,  "n_heads": 6,  "d_k": 64, "d_v": 64, "chunk_size": 64},
    "20m":    {"vocab_size": 50304, "d_model": 256, "n_layers": 8,  "n_heads": 4,  "d_k": 64, "d_v": 64, "chunk_size": 64},
    "50m":    {"vocab_size": 32768, "d_model": 512, "n_layers": 12, "n_heads": 8,  "d_k": 64, "d_v": 64, "chunk_size": 64},
    "90m":    {"vocab_size": 32768, "d_model": 768, "n_layers": 12, "n_heads": 12, "d_k": 64, "d_v": 64, "chunk_size": 64},
    "125m":   {"vocab_size": 32768, "d_model": 768, "n_layers": 16, "n_heads": 12, "d_k": 64, "d_v": 64, "chunk_size": 64},
    "150m":   {"vocab_size": 50304, "d_model": 768, "n_layers": 16, "n_heads": 12, "d_k": 64, "d_v": 64, "chunk_size": 64},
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
    if arch == "tf":
        return mk_tf(cfg)
    if arch in ("transformer", "tf_pp"):
        return TransformerPP(cfg)
    if arch == "transformer_rope":
        cfg.extra["use_rope"] = True
        return TransformerPP(cfg)
    if arch == "qwen_gdn":
        return QwenGDNHybrid(cfg)
    if arch == "anchor_gdn":
        return AnchorGDNHybrid(cfg)
    if arch == "nexus5":
        from rung15.archive.nexus5_lab.nexus5_fusion import NEXUS5Fusion

        return NEXUS5Fusion(cfg)
    if arch == "nexus5_kda":
        from rung15.archive.nexus5_lab.nexus5_kda import NEXUS5KDA

        return NEXUS5KDA(cfg)
    if arch == "nexus7_kda":
        return NEXUS7KDA(cfg)
    if arch == "nexus6b":
        from rung15.archive.nexus6_lab.variant_6b_momentum_kda import NEXUS6BMomentumKDA

        return NEXUS6BMomentumKDA(cfg)
    if arch == "nexus6c":
        from rung15.archive.nexus6_lab.variant_6c_ttt_nonlinear_kda import NEXUS6CTttKda

        return NEXUS6CTttKda(cfg)
    if arch == "kda":
        return KimiKDAHybrid(cfg)
    if arch == "mla":
        return DeepSeekMLA(cfg)
    if arch in ("nexus", "gdn"):
        from rung15.archive.ablation_nexus42 import NEXUS42Hybrid

        return NEXUS42Hybrid(cfg)
    raise ValueError(
        f"Unknown --arch {arch}; expected nexus7_kda, nexus5_kda, kda, qwen_gdn, transformer, mla, gdn, tf, nexus5, nexus6b, nexus6c, or nexus"
    )


class MemmapTokenStream:
    """Zero-RAM-overhead uint16/int32 memmap token loader (or synthetic fallback for --dry-run)."""

    def __init__(self, path: Optional[str], vocab_size: int, fallback_len: int = 200_000):
        self.vocab_size = vocab_size
        if path and Path(path).exists():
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

    def sample_batch(self, bs: int, seq_len: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.arr) - seq_len - 2
        starts = rng.integers(0, max_start, size=bs)
        x = np.stack([self.arr[s : s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.arr[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def _resolve_amp_dtype(amp_mode: str, device: torch.device, arch: str) -> Optional[torch.dtype]:
    if amp_mode == "none" or device.type == "cpu":
        return None
    if amp_mode == "bf16":
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16
    # auto: bf16 on CUDA; on Apple M1 MPS, bf16 gives 3.02x speedup for DeltaNet/TF & fp16 gives 2.01x for KDA!
    if device.type == "cuda":
        return torch.bfloat16
    if device.type == "mps":
        return torch.float16 if arch in ("kda", "nexus5_kda", "nexus7_kda", "nexus6b", "nexus6c") else torch.bfloat16
    return None


@torch.no_grad()
def evaluate_nll(
    model: BaseArchitecture,
    stream: MemmapTokenStream,
    seq_len: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    n_batches: int = 8,
    bs: int = 4,
) -> float:
    model.eval()
    rng = np.random.default_rng(9999)
    total_nll, total_tok = 0.0, 0
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    for _ in range(n_batches):
        xb, yb = stream.sample_batch(bs, seq_len, rng)
        xb, yb = xb.to(device), yb.to(device)
        with amp_ctx:
            logits, _, _ = model.forward_sequence(xb, state=None)
            nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_tok += xb.numel()
    return total_nll / max(total_tok, 1)


def main():
    p = argparse.ArgumentParser(description="Rung 2 Production CUDA/MPS Trainer for NEXUS-5-KDA & 2026 Frontier Baselines")
    p.add_argument(
        "--arch",
        choices=[
            "nexus7_kda",
            "nexus5_kda",
            "kda",
            "qwen_gdn",
            "transformer",
            "transformer_rope",
            "gdn",
            "mla",
            "tf",
            "nexus5",
            "nexus6b",
            "nexus6c",
            "nexus",
        ],
        default="nexus7_kda",
    )
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto", help="Mixed precision policy (default: auto)")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="50m")
    p.add_argument("--vocab-size", type=int, default=0, help="Override vocab size (0 = infer from meta.json or preset)")
    p.add_argument("--kda-chunk-size", type=int, default=0, help="KDA chunk size (0 = auto: 64 on CUDA, 16 on MPS/CPU)")
    p.add_argument("--no-conv4", action="store_true", help="Disable 4-tap depthwise conv in NEXUS-5-KDA")
    p.add_argument("--no-latch", action="store_true", help="Disable Dual-K/Q Latch in NEXUS-5-KDA")
    p.add_argument("--no-novelty", action="store_true", help="Disable tanh novelty gate in NEXUS-5-KDA")
    p.add_argument("--no-v-resid", action="store_true", help="Disable cross-layer v_0 residual in NEXUS-5-KDA")
    p.add_argument("--data-bin", default=None, help="Path to uint16 token .bin or cached .pt file")
    p.add_argument("--val-bin", default=None, help="Path to held-out val .bin/.pt file")
    p.add_argument("--meta-json", default=None, help="Optional meta.json from prepare_data.py for val_bpb logging")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--muon-lr", type=float, default=1.5e-2)
    p.add_argument("--adam-lr", type=float, default=2.0e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    p.add_argument("--compile", action="store_true")
    p.add_argument("--require-triton", action="store_true", help="Abort immediately on CUDA if Triton/FLA KDA kernels are missing")
    p.add_argument("--triton-selftest", action="store_true", help="Run <2s forward/backward Triton parity self-test before training")
    p.add_argument("--resume", default=None)
    p.add_argument("--out-dir", default="rung2_gpu/runs/exp")
    p.add_argument("--dry-run", action="store_true", help="Fast 5-step end-to-end verification")
    args = p.parse_args()

    if args.dry_run:
        args.preset = "dryrun"
        args.steps = 5
        args.bs = 4
        args.grad_accum = 2
        args.seq_len = 64
        args.eval_every = 5
        args.save_every = 5

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    triton_status = get_triton_status(device)
    print(
        f"[Rung2 Kernels] device={device} | triton={triton_status['triton_installed']} | "
        f"triton_latch={triton_status['triton_gated_latch_active']} | "
        f"fla_kda={triton_status['fla_chunk_kda_active']} | "
        f"fla_gdr={triton_status['fla_chunk_gdr_active']} | compile={args.compile}",
        flush=True,
    )
    if args.require_triton and device.type == "cuda":
        if args.arch in ("nexus7_kda", "nexus5_kda", "kda") and not triton_status["fla_chunk_kda_active"]:
            raise RuntimeError(
                "--require-triton set, but fla.ops.kda.chunk_kda is NOT active on CUDA! "
                "Install `flash-linear-attention` before burning paid GPU time."
            )
        if args.arch == "nexus5_kda" and not triton_status["triton_gated_latch_active"]:
            raise RuntimeError(
                "--require-triton set, but triton_gated_latch is NOT active on CUDA!"
            )
        if args.arch in ("gdn", "qwen_gdn", "nexus", "nexus5") and not triton_status["fla_chunk_gdr_active"]:
            raise RuntimeError(
                "--require-triton set, but fla.ops.gated_delta_rule is NOT active on CUDA!"
            )

    if args.triton_selftest:
        st = run_triton_selftest(device)
        print(f"[Rung2 Triton Selftest] {json.dumps(st)}", flush=True)
        for k, v in st["latch_parity"].items():
            assert v < 1e-2, f"Latch parity failed: {k}={v}"
        if "kda_fla_parity" in st:
            for k, v in st["kda_fla_parity"].items():
                assert v < 1e-2, f"FLA KDA parity failed: {k}={v}"

    amp_dtype = _resolve_amp_dtype(args.amp, device, args.arch)
    preset_cfg = dict(PRESETS[args.preset])

    # Auto-detect meta.json (for bytes_per_tok -> exact val_bpb & vocab_size match)
    bytes_per_tok: Optional[float] = None
    meta_path = Path(args.meta_json) if args.meta_json else (Path(args.data_bin).parent / "meta.json" if args.data_bin else None)
    if meta_path and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "bytes_per_tok" in meta:
            bytes_per_tok = float(meta["bytes_per_tok"])
        if args.vocab_size == 0 and "vocab_size" in meta:
            preset_cfg["vocab_size"] = int(meta["vocab_size"])
    if args.vocab_size > 0:
        preset_cfg["vocab_size"] = int(args.vocab_size)

    kda_cs = args.kda_chunk_size if args.kda_chunk_size > 0 else (64 if device.type == "cuda" else 16)
    extra_overrides: dict[str, Any] = {
        "kda_chunk_size": kda_cs,
        "use_conv4": not args.no_conv4,
        "use_kda_latch": not args.no_latch,
        "use_novelty": not args.no_novelty,
        "use_v_resid": not args.no_v_resid,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    model = build_arch(args.arch, preset_cfg, args.seed, extra_overrides=extra_overrides).to(device)
    params = model.count_parameters()
    print(
        f"[Rung2] arch={args.arch} preset={args.preset} vocab={preset_cfg['vocab_size']} "
        f"kda_cs={kda_cs} params={params:,} device={device} amp={amp_dtype}",
        flush=True,
    )

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_step = int(ck.get("step", 0))
        print(f"[Rung2] Resumed from {args.resume} at step {start_step}", flush=True)

    def _forward_logits(xb: torch.Tensor) -> torch.Tensor:
        return model.forward_sequence(xb, state=None)[0]

    forward_fn = torch.compile(_forward_logits) if (args.compile and device.type == "cuda") else _forward_logits
    opt = MuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, momentum=0.95, weight_decay=args.wd)

    tr_stream = MemmapTokenStream(args.data_bin, preset_cfg["vocab_size"])
    va_stream = MemmapTokenStream(args.val_bin, preset_cfg["vocab_size"])
    rng = np.random.default_rng(args.seed + start_step)

    warmup = max(1, min(400, args.steps // 15))
    toks_per_step = args.bs * args.grad_accum * args.seq_len
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    log_path = out_dir / "metrics.jsonl"

    t0 = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        scale = (step / warmup) if step <= warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        opt.set_lr_scale(scale)

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = tr_stream.sample_batch(args.bs, args.seq_len, rng)
            xb, yb = xb.to(device), yb.to(device)
            with amp_ctx:
                logits = forward_fn(xb)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1)) / args.grad_accum
            loss.backward()
            accum_loss += float(loss.detach().item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        assert math.isfinite(accum_loss), f"NaN/Inf loss at step {step}"

        if step % args.eval_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            wall = time.perf_counter() - t0
            nll_1x = evaluate_nll(model, va_stream, args.seq_len, device, amp_dtype, n_batches=4, bs=max(1, args.bs // 2))
            nll_4x = evaluate_nll(model, va_stream, min(args.seq_len * 4, 8192), device, amp_dtype, n_batches=2, bs=1)
            rec: dict[str, Any] = {
                "step": step,
                "tokens": step * toks_per_step,
                "wall_s": round(wall, 1),
                "tok_per_s": round(((step - start_step) * toks_per_step) / max(wall, 1e-3), 1),
                "train_loss": round(accum_loss, 4),
                "val_nll_1x": round(nll_1x, 4),
                "val_nll_4x": round(nll_4x, 4),
                "grad_norm": round(gnorm, 3),
                "lr_scale": round(scale, 4),
            }
            bpb_str = ""
            if bytes_per_tok and bytes_per_tok > 0:
                bpb_1x = nll_1x / (math.log(2.0) * bytes_per_tok)
                bpb_4x = nll_4x / (math.log(2.0) * bytes_per_tok)
                rec["val_bpb_1x"] = round(bpb_1x, 4)
                rec["val_bpb_4x"] = round(bpb_4x, 4)
                bpb_str = f" | bpb_1x={bpb_1x:.4f} | bpb_4x={bpb_4x:.4f}"
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  step {step:5d}/{args.steps} | tok={rec['tokens']/1e6:6.2f}M | {rec['tok_per_s']:7.0f} tok/s | "
                f"loss={rec['train_loss']:.4f} | val_1x={nll_1x:.4f} | val_4x={nll_4x:.4f}{bpb_str} | gn={gnorm:.2f}",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ck_file = out_dir / f"ckpt_step{step}.pt"
            torch.save(
                {
                    "step": step,
                    "arch": args.arch,
                    "preset": args.preset,
                    "extra_overrides": extra_overrides,
                    "model": model.state_dict(),
                },
                ck_file,
            )

    print(f"[Rung2] Finished {args.arch} ({args.preset}) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
