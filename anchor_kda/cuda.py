"""Optional CUDA and FLA kernels with PyTorch fallbacks."""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Optional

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


def get_triton_status(device: Optional[torch.device] = None) -> dict[str, Any]:
    """Return a clean diagnostic summary of active CUDA/Triton kernels."""
    is_cuda = (device.type == "cuda") if device is not None else torch.cuda.is_available()
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_is_cuda": bool(is_cuda),
        "triton_installed": bool(HAS_TRITON),
        "fla_chunk_kda_active": bool(is_cuda and HAS_FLA_KDA),
        "fla_chunk_gdr_active": bool(is_cuda and HAS_FLA_GDR),
    }


# ---------------------------------------------------------------------------
def try_fla_chunk_kda(
    q: torch.Tensor,  # [B, H, L, d_k]
    k: torch.Tensor,  # [B, H, L, d_k]
    v: torch.Tensor,  # [B, H, L, d_v]
    alpha: torch.Tensor,  # [B, H, L, d_k] in (0, 1)
    beta: torch.Tensor,  # [B, H, L]
    S0: torch.Tensor,  # [B, H, d_k, d_v]
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Dispatch to `fla.ops.kda.chunk_kda` fused Triton kernel on CUDA (BT=64 in SRAM).

    Returns None when not on CUDA or `fla` is unavailable; loudly warns ONCE if `fla`
    raises an error instead of silently swallowing it.
    """
    global _WARNED_FLA_KDA
    if not (
        HAS_FLA_KDA
        and q.is_cuda
        and _FLA_CHUNK_KDA is not None
        and torch.float64 not in (q.dtype, k.dtype, v.dtype)
    ):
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
        with torch.cuda.device(q.device):
            o_fla, s_fla = _FLA_CHUNK_KDA(**kwargs)
        return o_fla.transpose(1, 2).contiguous().to(orig_dtype), s_fla.to(orig_dtype)
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        if not _WARNED_FLA_KDA:
            _WARNED_FLA_KDA = True
            warnings.warn(
                f"[AnchorKDA] fla.ops.kda.chunk_kda failed on CUDA ({type(exc).__name__}: {exc}); "
                "falling back to PyTorch chunkwise WY KDA.",
                RuntimeWarning,
                stacklevel=2,
            )
        return None


# ---------------------------------------------------------------------------
def _check_gradient(tensor: torch.Tensor, label: str) -> None:
    if tensor.grad is None or not torch.isfinite(tensor.grad).all():
        raise RuntimeError(f"Missing or non-finite gradient for {label}")
    if float(tensor.grad.abs().max().item()) == 0.0:
        raise RuntimeError(f"Zero gradient for {label}")


def _check_parity(actual: torch.Tensor, ref: torch.Tensor, label: str, atol: float) -> float:
    if actual.shape != ref.shape:
        raise RuntimeError(
            f"Shape mismatch for {label}: got {tuple(actual.shape)}, expected {tuple(ref.shape)}"
        )
    actual_f = actual.detach().float().cpu()
    if not torch.isfinite(actual_f).all():
        raise RuntimeError(f"Non-finite output for {label}")
    err = float((actual_f - ref.detach().float().cpu()).abs().max().item())
    if err > atol:
        raise RuntimeError(f"Parity check failed for {label}: max_err={err:.4e} > {atol:.4e}")
    return err


def run_triton_selftest(device: Optional[torch.device] = None) -> dict[str, Any]:
    """Run FLA forward and backward checks on the target device."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    status = get_triton_status(device)
    out: dict[str, Any] = {"status": status}

    # Verify KDA parity (both fp32 and mixed fp32-qk / bf16-v forward+backward!) when FLA is active on CUDA
    if status["fla_chunk_kda_active"]:
        from anchor_kda.kda import fast_chunkwise_kda

        torch.manual_seed(1)
        B, H, L, dk, dv = 2, 4, 128, 32, 32
        q = torch.nn.functional.normalize(torch.randn(B, H, L, dk, device=device), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(B, H, L, dk, device=device), dim=-1)
        v = torch.randn(B, H, L, dv, device=device)
        a = torch.sigmoid(torch.randn(B, H, L, dk, device=device) + 2.5)
        b = torch.sigmoid(torch.randn(B, H, L, device=device) - 0.5)
        S0 = torch.randn(B, H, dk, dv, device=device) * 0.1

        result = try_fla_chunk_kda(q, k, v, a, b, S0)
        if result is None:
            raise RuntimeError("FLA chunk_kda failed on fp32 inputs")
        o_fla, s_fla = result
        o_ref, s_ref = fast_chunkwise_kda(
            q.cpu(), k.cpu(), v.cpu(), a.cpu(), b.cpu(), S0.cpu(), chunk_size=16
        )

        # Also test exact autocast mixed-dtype training case (fp32 q/k + bf16 v) with Householder beta in (0, 2) & backward!
        q_m = q.detach().clone().requires_grad_(True)
        k_m = k.detach().clone().requires_grad_(True)
        v_m = v.detach().to(torch.bfloat16).clone().requires_grad_(True)
        a_m = a.detach().clone().requires_grad_(True)
        b_hh = (2.0 * b).detach().clone().requires_grad_(True)
        S0_m = S0.detach().clone().requires_grad_(True)
        res_bf16 = try_fla_chunk_kda(q_m, k_m, v_m, a_m, b_hh, S0_m)
        if res_bf16 is None:
            raise RuntimeError("FLA chunk_kda failed on mixed fp32/bf16 inputs")
        (res_bf16[0].float().sum() + res_bf16[1].float().sum()).backward()
        _check_gradient(q_m, "KDA query")
        _check_gradient(k_m, "KDA key")
        _check_gradient(v_m, "KDA value")
        _check_gradient(a_m, "KDA decay")
        _check_gradient(b_hh, "KDA write rate")
        _check_gradient(S0_m, "KDA initial state")

        o_hh_ref, s_hh_ref = fast_chunkwise_kda(
            q.cpu(), k.cpu(), v.cpu(), a.cpu(), (2.0 * b).cpu(), S0.cpu(), chunk_size=16
        )
        out["kda_fla_parity"] = {
            "fwd_out_max_err": _check_parity(o_fla, o_ref, "KDA fp32 output", 1e-3),
            "fwd_state_max_err": _check_parity(s_fla, s_ref, "KDA fp32 state", 1e-3),
        }
        out["kda_fla_householder_parity"] = {
            "fwd_out_max_err": _check_parity(res_bf16[0], o_hh_ref, "KDA Householder output", 0.15),
            "fwd_state_max_err": _check_parity(
                res_bf16[1], s_hh_ref, "KDA Householder state", 0.15
            ),
        }
        out["kda_fla_bf16_bwd_ok"] = True

    if status["fla_chunk_gdr_active"]:
        from anchor_kda.ops import fast_chunkwise_deltanet
        from anchor_kda.peers import QwenGDNBlock

        torch.manual_seed(2)
        B, H, L, dk, dv = 2, 4, 128, 32, 32
        qg = torch.nn.functional.normalize(
            torch.randn(B, H, L, dk, device=device), dim=-1
        ).requires_grad_(True)
        kg = torch.nn.functional.normalize(
            torch.randn(B, H, L, dk, device=device), dim=-1
        ).requires_grad_(True)
        vg = torch.randn(B, H, L, dv, device=device, dtype=torch.bfloat16, requires_grad=True)
        ag = torch.sigmoid(torch.randn(B, H, L, device=device) + 2.5).detach().requires_grad_(True)
        bg = torch.sigmoid(torch.randn(B, H, L, device=device) - 0.5).detach().requires_grad_(True)
        Sg = (torch.randn(B, H, dk, dv, device=device) * 0.1).detach().requires_grad_(True)
        og, sg_out = fast_chunkwise_deltanet(qg, kg, vg, ag, bg, Sg, chunk_size=64)
        (og.float().sum() + sg_out.float().sum()).backward()
        _check_gradient(qg, "GDN query")
        _check_gradient(kg, "GDN key")
        _check_gradient(vg, "GDN value")
        _check_gradient(ag, "GDN decay")
        _check_gradient(bg, "GDN write rate")
        _check_gradient(Sg, "GDN initial state")

        # Verify FLA chunk_gated_delta_rule Householder beta in (0, 2) matches pure-PyTorch CPU reference!
        qg_h = qg.detach().clone().requires_grad_(True)
        kg_h = kg.detach().clone().requires_grad_(True)
        vg_h = vg.detach().clone().requires_grad_(True)
        ag_h = ag.detach().clone().requires_grad_(True)
        bg_hh = (2.0 * bg.detach()).clone().requires_grad_(True)
        Sg_h = Sg.detach().clone().requires_grad_(True)
        og_hh, sg_hh = fast_chunkwise_deltanet(qg_h, kg_h, vg_h, ag_h, bg_hh, Sg_h, chunk_size=64)
        (og_hh.float().sum() + sg_hh.float().sum()).backward()
        _check_gradient(qg_h, "Householder GDN query")
        _check_gradient(kg_h, "Householder GDN key")
        _check_gradient(vg_h, "Householder GDN value")
        _check_gradient(ag_h, "Householder GDN decay")
        _check_gradient(bg_hh, "Householder GDN write rate")
        _check_gradient(Sg_h, "Householder GDN initial state")
        og_hh_ref, sg_hh_ref = fast_chunkwise_deltanet(
            qg.detach().cpu(),
            kg.detach().cpu(),
            vg.detach().float().cpu(),
            ag.detach().cpu(),
            (2.0 * bg.detach()).cpu(),
            Sg.detach().cpu(),
            chunk_size=16,
        )
        out["gdr_fla_householder_parity"] = {
            "fwd_out_max_err": _check_parity(og_hh, og_hh_ref, "GDN Householder output", 0.15),
            "fwd_state_max_err": _check_parity(sg_hh, sg_hh_ref, "GDN Householder state", 0.15),
        }
        out["gdr_fla_householder_bf16_bwd_ok"] = True

        # Also verify full QwenGDNBlock & AnchorGDNBlock (Householder beta in (0,2) + gated v_0) bf16 forward+backward!
        for tag, use_hh, use_v0 in [
            ("qwen_gdn_block_bf16_ok", False, False),
            ("anchor_gdn_block_bf16_ok", True, True),
        ]:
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
            v0b = (
                torch.randn(2, 4, 128, 32, device=device, dtype=torch.bfloat16) if use_v0 else None
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                yb, _ = blk.forward_parallel(xb, blk.init_state(2, device), v0=v0b)
                loss_b = yb.float().pow(2).mean()
            loss_b.backward()
            if not torch.isfinite(loss_b):
                raise RuntimeError(f"Non-finite loss for {tag}")
            _check_gradient(xb, f"{tag} input")
            for pn, pp in blk.named_parameters():
                if pp.grad is None or not torch.isfinite(pp.grad).all():
                    raise RuntimeError(f"Missing or non-finite gradient for {tag} {pn}")
            out[tag] = True
        out["gdr_fla_bf16_bwd_ok"] = True
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(run_triton_selftest(), indent=2))
