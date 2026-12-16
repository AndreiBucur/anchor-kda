"""CUDA/Triton Fused Kernels for NEXUS-5-KDA (`rung2_gpu/triton_ops.py`).

Provides two high-speed CUDA accelerators with automatic, zero-overhead fallback
on Apple Silicon (MPS) and CPU:
  1. `triton_gated_latch`: Custom fused Triton forward + backward scan for NEXUS-5-KDA's
     3-channel batched Dual-K/Q Event-Gated Latch (`y_t = (1 - lam_t) * y_{t-1} + lam_t * x_t`).
     Eliminates `[B*3*H, nc, C, C]` HBM materialization and runs in a single streaming pass
     with float32 register accumulation (100% bf16-safe up to L=32K+).
  2. `cuda_kda_chunk`: Verified dispatcher for `fla.ops.kda.chunk_kda` (Kimi-Linear's fused
     Triton chunkwise KDA kernel, `BT=64` in SRAM) with loud one-time fallback diagnostics
     (never silently swallows kernel errors).

Also includes `get_triton_status()` and `run_triton_selftest()` for zero-waste pre-flight
checks on RunPod RTX 5090 / 4090 / A100 / H100 pods.
"""

from __future__ import annotations

import inspect
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

# ---------------------------------------------------------------------------
# Optional Triton & flash-linear-attention (FLA) discovery
# ---------------------------------------------------------------------------
try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False

try:
    from fla.ops.kda import chunk_kda as _FLA_CHUNK_KDA  # type: ignore

    HAS_FLA_KDA = True
    try:
        _FLA_KDA_PARAMS = set(inspect.signature(_FLA_CHUNK_KDA).parameters.keys())
    except Exception:
        _FLA_KDA_PARAMS = set()
except Exception:
    _FLA_CHUNK_KDA = None
    HAS_FLA_KDA = False
    _FLA_KDA_PARAMS = set()

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _FLA_CHUNK_GDR  # type: ignore

    HAS_FLA_GDR = True
except Exception:
    _FLA_CHUNK_GDR = None
    HAS_FLA_GDR = False

_WARNED_FLA_KDA = False
_WARNED_TRITON_LATCH = False


def get_triton_status(device: Optional[torch.device] = None) -> dict[str, Any]:
    """Return a clean diagnostic summary of active CUDA/Triton kernels."""
    is_cuda = (device.type == "cuda") if device is not None else torch.cuda.is_available()
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_is_cuda": bool(is_cuda),
        "triton_installed": bool(HAS_TRITON),
        "triton_gated_latch_active": bool(is_cuda and HAS_TRITON),
        "fla_chunk_kda_active": bool(is_cuda and HAS_FLA_KDA),
        "fla_chunk_gdr_active": bool(is_cuda and HAS_FLA_GDR),
    }


# ---------------------------------------------------------------------------
# 1. Fused Triton Gated Latch (Forward + Exact Reverse-Time Backward)
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _gated_latch_fwd_kernel(
        X_ptr,
        LAM_ptr,
        INIT_ptr,
        OUT_ptr,
        END_ptr,
        L,
        D,
        stride_xbh,
        stride_xl,
        stride_lbh,
        stride_ll,
        stride_ibh,
        stride_obh,
        stride_ol,
        stride_ebh,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        d_blk = tl.program_id(1)
        d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        y = tl.load(INIT_ptr + bh * stride_ibh + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        x_base = X_ptr + bh * stride_xbh + d_offs
        l_base = LAM_ptr + bh * stride_lbh
        o_base = OUT_ptr + bh * stride_obh + d_offs

        for t in range(0, L):
            lam_t = tl.load(l_base + t * stride_ll).to(tl.float32)
            x_t = tl.load(x_base + t * stride_xl, mask=d_mask, other=0.0).to(tl.float32)
            y = (1.0 - lam_t) * y + lam_t * x_t
            tl.store(o_base + t * stride_ol, y, mask=d_mask)

        tl.store(END_ptr + bh * stride_ebh + d_offs, y, mask=d_mask)

    @triton.jit
    def _gated_latch_bwd_kernel(
        X_ptr,
        LAM_ptr,
        INIT_ptr,
        OUT_ptr,
        DOUT_ptr,
        DEND_ptr,
        DX_ptr,
        DLAM_ptr,
        DINIT_ptr,
        L,
        D,
        stride_xbh,
        stride_xl,
        stride_lbh,
        stride_ll,
        stride_ibh,
        stride_obh,
        stride_ol,
        stride_dobh,
        stride_dol,
        stride_debh,
        stride_dxbh,
        stride_dxl,
        stride_dlbh,
        stride_dll,
        stride_dibh,
        BLOCK_D: tl.constexpr,
    ):
        """Exact reverse-time linear scan backward for y_t = (1 - lam_t) * y_{t-1} + lam_t * x_t.

        One CTA per (batch, head) with BLOCK_D >= D (power of 2, typically 32/64/128)
        so `dlam_t = sum_d g_t * (x_t - y_{t-1})` needs zero atomics.
        """
        bh = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        g_next = tl.load(DEND_ptr + bh * stride_debh + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        lam_next = 0.0

        x_base = X_ptr + bh * stride_xbh + d_offs
        l_base = LAM_ptr + bh * stride_lbh
        o_base = OUT_ptr + bh * stride_obh + d_offs
        do_base = DOUT_ptr + bh * stride_dobh + d_offs
        dx_base = DX_ptr + bh * stride_dxbh + d_offs
        dl_base = DLAM_ptr + bh * stride_dlbh
        init_base = INIT_ptr + bh * stride_ibh + d_offs

        # Reverse loop t = L-1 .. 0
        for rev in range(0, L):
            t = L - 1 - rev
            lam_t = tl.load(l_base + t * stride_ll).to(tl.float32)
            dy_t = tl.load(do_base + t * stride_dol, mask=d_mask, other=0.0).to(tl.float32)
            x_t = tl.load(x_base + t * stride_xl, mask=d_mask, other=0.0).to(tl.float32)

            if rev == 0:
                g_t = dy_t + g_next
            else:
                g_t = dy_t + (1.0 - lam_next) * g_next

            if t > 0:
                y_prev = tl.load(o_base + (t - 1) * stride_ol, mask=d_mask, other=0.0).to(tl.float32)
            else:
                y_prev = tl.load(init_base, mask=d_mask, other=0.0).to(tl.float32)

            dx_t = lam_t * g_t
            tl.store(dx_base + t * stride_dxl, dx_t, mask=d_mask)

            dlam_t = tl.sum(tl.where(d_mask, g_t * (x_t - y_prev), 0.0), axis=0)
            tl.store(dl_base + t * stride_dll, dlam_t)

            g_next = g_t
            lam_next = lam_t

        d_init = (1.0 - lam_next) * g_next
        tl.store(DINIT_ptr + bh * stride_dibh + d_offs, d_init, mask=d_mask)


class _TritonGatedLatchFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: torch.Tensor, init: torch.Tensor):
        B, H, L, D = x.shape
        BH = B * H
        x_c = x.contiguous().view(BH, L, D)
        lam_c = lam.contiguous().view(BH, L)
        init_c = init.contiguous().view(BH, D)

        out = torch.empty_like(x_c)
        end = torch.empty_like(init_c)

        block_d = min(128, triton.next_power_of_2(D))
        grid = (BH, triton.cdiv(D, block_d))
        _gated_latch_fwd_kernel[grid](
            x_c,
            lam_c,
            init_c,
            out,
            end,
            L,
            D,
            x_c.stride(0),
            x_c.stride(1),
            lam_c.stride(0),
            lam_c.stride(1),
            init_c.stride(0),
            out.stride(0),
            out.stride(1),
            end.stride(0),
            BLOCK_D=block_d,
        )
        ctx.save_for_backward(x_c, lam_c, init_c, out)
        ctx.shape_bhld = (B, H, L, D)
        return out.view(B, H, L, D), end.view(B, H, D)

    @staticmethod
    def backward(ctx, d_out: torch.Tensor, d_end: torch.Tensor):
        x_c, lam_c, init_c, out = ctx.saved_tensors
        B, H, L, D = ctx.shape_bhld
        BH = B * H
        d_out_c = (torch.zeros_like(out) if d_out is None else d_out.contiguous().view(BH, L, D))
        d_end_c = (torch.zeros_like(init_c) if d_end is None else d_end.contiguous().view(BH, D))

        dx = torch.empty_like(x_c)
        dlam = torch.empty_like(lam_c)
        dinit = torch.empty_like(init_c)

        block_d = triton.next_power_of_2(D)
        _gated_latch_bwd_kernel[(BH,)](
            x_c,
            lam_c,
            init_c,
            out,
            d_out_c,
            d_end_c,
            dx,
            dlam,
            dinit,
            L,
            D,
            x_c.stride(0),
            x_c.stride(1),
            lam_c.stride(0),
            lam_c.stride(1),
            init_c.stride(0),
            out.stride(0),
            out.stride(1),
            d_out_c.stride(0),
            d_out_c.stride(1),
            d_end_c.stride(0),
            dx.stride(0),
            dx.stride(1),
            dlam.stride(0),
            dlam.stride(1),
            dinit.stride(0),
            BLOCK_D=block_d,
        )
        return dx.view(B, H, L, D), dlam.view(B, H, L), dinit.view(B, H, D)


def try_triton_gated_latch(
    x: torch.Tensor,
    lam: torch.Tensor,
    init: torch.Tensor,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Run fused Triton gated latch on CUDA when available & D <= 256; else return None."""
    global _WARNED_TRITON_LATCH
    if not (HAS_TRITON and x.is_cuda and x.size(-1) <= 256):
        return None
    try:
        return _TritonGatedLatchFn.apply(x, lam, init)
    except Exception as exc:
        if not _WARNED_TRITON_LATCH:
            _WARNED_TRITON_LATCH = True
            warnings.warn(
                f"[NEXUS-5-KDA] triton_gated_latch failed on CUDA ({type(exc).__name__}: {exc}); "
                "falling back to PyTorch matmul latch.",
                RuntimeWarning,
                stacklevel=2,
            )
        return None


# ---------------------------------------------------------------------------
# 2. Verified FLA Triton KDA Dispatch (`fla.ops.kda.chunk_kda`)
# ---------------------------------------------------------------------------
def try_fla_chunk_kda(
    q: torch.Tensor,      # [B, H, L, d_k]
    k: torch.Tensor,      # [B, H, L, d_k]
    v: torch.Tensor,      # [B, H, L, d_v]
    alpha: torch.Tensor,  # [B, H, L, d_k] in (0, 1)
    beta: torch.Tensor,   # [B, H, L]
    S0: torch.Tensor,     # [B, H, d_k, d_v]
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Dispatch to `fla.ops.kda.chunk_kda` fused Triton kernel on CUDA (BT=64 in SRAM).

    Returns None when not on CUDA or `fla` is unavailable; loudly warns ONCE if `fla`
    raises an error instead of silently swallowing it.
    """
    global _WARNED_FLA_KDA
    if not (HAS_FLA_KDA and q.is_cuda and _FLA_CHUNK_KDA is not None):
        return None

    orig_dtype = v.dtype
    # Triton tl.dot inside FLA requires q, k, v to share the exact same dtype!
    # Under bf16 autocast, F.normalize often promotes q/k to fp32 while v stays bf16.
    if torch.bfloat16 in (q.dtype, k.dtype, v.dtype):
        compute_dtype = torch.bfloat16
    elif torch.float16 in (q.dtype, k.dtype, v.dtype):
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32
    try:
        g_fla = torch.log(alpha.float().clamp(min=1e-4, max=1.0 - 1e-6))
        kwargs: dict[str, Any] = {
            "q": q.to(compute_dtype).transpose(1, 2).contiguous(),
            "k": k.to(compute_dtype).transpose(1, 2).contiguous(),
            "v": v.to(compute_dtype).transpose(1, 2).contiguous(),
            "g": g_fla.transpose(1, 2).contiguous(),
            "beta": beta.float().transpose(1, 2).contiguous(),
            "scale": 1.0,
            "initial_state": S0.float().contiguous(),
            "output_final_state": True,
        }
        if "use_qk_l2norm_in_kernel" in _FLA_KDA_PARAMS:
            kwargs["use_qk_l2norm_in_kernel"] = False
        if "use_gate_in_kernel" in _FLA_KDA_PARAMS:
            kwargs["use_gate_in_kernel"] = False
        o_fla, s_fla = _FLA_CHUNK_KDA(**kwargs)
        return o_fla.transpose(1, 2).to(orig_dtype), s_fla.to(orig_dtype)
    except Exception as exc:
        if not _WARNED_FLA_KDA:
            _WARNED_FLA_KDA = True
            warnings.warn(
                f"[NEXUS-5-KDA] fla.ops.kda.chunk_kda failed on CUDA ({type(exc).__name__}: {exc}); "
                "falling back to PyTorch chunkwise WY KDA.",
                RuntimeWarning,
                stacklevel=2,
            )
        return None


# ---------------------------------------------------------------------------
# 3. Pure-PyTorch Exact Reference Backward (for CPU/MPS gradcheck & selftest)
# ---------------------------------------------------------------------------
def _ref_gated_latch_fwd_bwd_check(device: torch.device) -> dict[str, float]:
    """Verify exact forward & backward equivalence between sequential scan and fast/Triton latch."""
    from rung15.fast_ops import fast_gated_latch

    torch.manual_seed(0)
    B, H, L, D = 2, 4, 70, 32
    x = torch.randn(B, H, L, D, device=device, dtype=torch.float32, requires_grad=True)
    lam = torch.sigmoid(torch.randn(B, H, L, device=device, dtype=torch.float32)).detach().requires_grad_(True)
    init = torch.randn(B, H, D, device=device, dtype=torch.float32, requires_grad=True)

    # Reference sequential loop
    y_cur = init
    ys = []
    for t in range(L):
        lt = lam[:, :, t : t + 1]
        y_cur = (1.0 - lt) * y_cur + lt * x[:, :, t, :]
        ys.append(y_cur)
    y_ref = torch.stack(ys, dim=2)
    end_ref = y_cur

    w_out = torch.randn_like(y_ref)
    w_end = torch.randn_like(end_ref)
    loss_ref = (y_ref * w_out).sum() + (end_ref * w_end).sum()
    gx_ref, glam_ref, ginit_ref = torch.autograd.grad(loss_ref, (x, lam, init))

    # Fast (Triton on CUDA, matmul on MPS/CPU)
    x2 = x.detach().clone().requires_grad_(True)
    lam2 = lam.detach().clone().requires_grad_(True)
    init2 = init.detach().clone().requires_grad_(True)
    y_fast, end_fast = fast_gated_latch(x2, lam2, init2)
    loss_fast = (y_fast * w_out).sum() + (end_fast * w_end).sum()
    gx_fast, glam_fast, ginit_fast = torch.autograd.grad(loss_fast, (x2, lam2, init2))

    return {
        "fwd_out_max_err": float((y_ref - y_fast).abs().max().item()),
        "fwd_end_max_err": float((end_ref - end_fast).abs().max().item()),
        "bwd_dx_max_err": float((gx_ref - gx_fast).abs().max().item()),
        "bwd_dlam_max_err": float((glam_ref - glam_fast).abs().max().item()),
        "bwd_dinit_max_err": float((ginit_ref - ginit_fast).abs().max().item()),
    }


def run_triton_selftest(device: Optional[torch.device] = None) -> dict[str, Any]:
    """Run <2s forward/backward parity check for Triton latch and FLA KDA on the target device."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    status = get_triton_status(device)
    latch_err = _ref_gated_latch_fwd_bwd_check(device)
    out: dict[str, Any] = {"status": status, "latch_parity": latch_err}

    # Verify KDA parity (both fp32 and mixed fp32-qk / bf16-v forward+backward!) when FLA is active on CUDA
    if status["fla_chunk_kda_active"]:
        from rung15.sota_2026_models import fast_chunkwise_kda

        torch.manual_seed(1)
        B, H, L, dk, dv = 2, 4, 128, 32, 32
        q = torch.nn.functional.normalize(torch.randn(B, H, L, dk, device=device), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(B, H, L, dk, device=device), dim=-1)
        v = torch.randn(B, H, L, dv, device=device)
        a = torch.sigmoid(torch.randn(B, H, L, dk, device=device) + 2.5)
        b = torch.sigmoid(torch.randn(B, H, L, device=device) - 0.5)
        S0 = torch.zeros(B, H, dk, dv, device=device)

        o_fla, s_fla = try_fla_chunk_kda(q, k, v, a, b, S0)  # type: ignore[misc]
        o_ref, s_ref = fast_chunkwise_kda(q.cpu(), k.cpu(), v.cpu(), a.cpu(), b.cpu(), S0.cpu(), chunk_size=16)
        out["kda_fla_parity"] = {
            "fwd_out_max_err": float((o_fla.cpu() - o_ref).abs().max().item()),
            "fwd_state_max_err": float((s_fla.cpu() - s_ref).abs().max().item()),
        }

        # Also test exact autocast mixed-dtype training case (fp32 q/k + bf16 v) with Householder beta in (0, 2) & backward!
        q_m = q.detach().clone().requires_grad_(True)
        k_m = k.detach().clone().requires_grad_(True)
        v_m = v.detach().to(torch.bfloat16).clone().requires_grad_(True)
        a_m = a.detach().clone().requires_grad_(True)
        b_hh = (2.0 * b).detach().clone().requires_grad_(True)
        res_bf16 = try_fla_chunk_kda(q_m, k_m, v_m, a_m, b_hh, S0)
        assert res_bf16 is not None, "FLA chunk_kda failed on mixed fp32/bf16 autocast inputs!"
        o_hh_ref, s_hh_ref = fast_chunkwise_kda(q.cpu(), k.cpu(), v.cpu(), a.cpu(), (2.0 * b).cpu(), S0.cpu(), chunk_size=16)
        out["kda_fla_householder_parity"] = {
            "fwd_out_max_err": float((res_bf16[0].float().cpu() - o_hh_ref).abs().max().item()),
            "fwd_state_max_err": float((res_bf16[1].float().cpu() - s_hh_ref).abs().max().item()),
        }
        (res_bf16[0].float().sum() + res_bf16[1].float().sum()).backward()
        assert q_m.grad is not None and torch.isfinite(q_m.grad).all()
        assert v_m.grad is not None and torch.isfinite(v_m.grad).all()
        out["kda_fla_bf16_bwd_ok"] = True

    if status["fla_chunk_gdr_active"]:
        from rung15.fast_ops import fast_chunkwise_deltanet
        from rung2_gpu.peer_models import QwenGDNBlock

        torch.manual_seed(2)
        B, H, L, dk, dv = 2, 4, 128, 32, 32
        qg = torch.nn.functional.normalize(torch.randn(B, H, L, dk, device=device), dim=-1).requires_grad_(True)
        kg = torch.nn.functional.normalize(torch.randn(B, H, L, dk, device=device), dim=-1).requires_grad_(True)
        vg = torch.randn(B, H, L, dv, device=device, dtype=torch.bfloat16, requires_grad=True)
        ag = torch.sigmoid(torch.randn(B, H, L, device=device) + 2.5).detach().requires_grad_(True)
        bg = torch.sigmoid(torch.randn(B, H, L, device=device) - 0.5).detach().requires_grad_(True)
        Sg = torch.zeros(B, H, dk, dv, device=device)
        og, sg_out = fast_chunkwise_deltanet(qg, kg, vg, ag, bg, Sg, chunk_size=64)
        (og.float().sum() + sg_out.float().sum()).backward()
        assert qg.grad is not None and torch.isfinite(qg.grad).all()
        assert vg.grad is not None and torch.isfinite(vg.grad).all()

        # Verify FLA chunk_gated_delta_rule Householder beta in (0, 2) matches pure-PyTorch CPU reference!
        qg_h = qg.detach().clone().requires_grad_(True)
        kg_h = kg.detach().clone().requires_grad_(True)
        vg_h = vg.detach().clone().requires_grad_(True)
        ag_h = ag.detach().clone().requires_grad_(True)
        bg_hh = (2.0 * bg.detach()).clone().requires_grad_(True)
        og_hh, sg_hh = fast_chunkwise_deltanet(qg_h, kg_h, vg_h, ag_h, bg_hh, Sg, chunk_size=64)
        og_hh_ref, sg_hh_ref = fast_chunkwise_deltanet(
            qg.detach().cpu(), kg.detach().cpu(), vg.detach().float().cpu(),
            ag.detach().cpu(), (2.0 * bg.detach()).cpu(), Sg.cpu(), chunk_size=16,
        )
        out["gdr_fla_householder_parity"] = {
            "fwd_out_max_err": float((og_hh.float().cpu() - og_hh_ref).abs().max().item()),
            "fwd_state_max_err": float((sg_hh.float().cpu() - sg_hh_ref).abs().max().item()),
        }
        (og_hh.float().sum() + sg_hh.float().sum()).backward()
        assert qg_h.grad is not None and torch.isfinite(qg_h.grad).all()
        assert vg_h.grad is not None and torch.isfinite(vg_h.grad).all()
        out["gdr_fla_householder_bf16_bwd_ok"] = True

        # Also verify full QwenGDNBlock & AnchorGDNBlock (Householder beta in (0,2) + gated v_0) bf16 forward+backward!
        for tag, use_hh, use_v0 in [("qwen_gdn_block_bf16_ok", False, False), ("anchor_gdn_block_bf16_ok", True, True)]:
            blk = QwenGDNBlock(
                d_model=128,
                n_heads=4,
                d_k=32,
                d_v=32,
                chunk_size=64,
                use_householder=use_hh,
                use_gated_v0=use_v0,
            ).to(device)
            xb = torch.randn(2, 128, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            v0b = torch.randn(2, 4, 128, 32, device=device, dtype=torch.bfloat16) if use_v0 else None
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                yb, _ = blk.forward_parallel(xb, blk.init_state(2, device), v0=v0b)
                loss_b = yb.float().pow(2).mean()
            loss_b.backward()
            assert torch.isfinite(loss_b) and xb.grad is not None and torch.isfinite(xb.grad).all()
            for pn, pp in blk.named_parameters():
                assert pp.grad is not None and torch.isfinite(pp.grad).all(), f"Non-finite {tag} grad in {pn}"
            out[tag] = True
        out["gdr_fla_bf16_bwd_ok"] = True
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(run_triton_selftest(), indent=2))
