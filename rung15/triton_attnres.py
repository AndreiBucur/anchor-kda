"""Fused Triton BlockAttnRes (Moonshot AI arXiv:2603.15031) forward + backward kernels.

Eliminates the ~25 eager PyTorch kernel launches per mixer and all cached `blocks_u` /
`partial_u` unit-RMSNorm activation copies:
  - Forward computes `alpha_i = softmax_i(q_eff^T unit_rms(B_i))` and `out = sum_i alpha_i B_i`
    in a single persistent-CTA Triton kernel, saving only tiny `[N, C]` fp32 scalars
    (`weights`, `inv_rms`, `logits`).
  - Backward computes exact `grad_B_0..grad_B_{C-1}` and deterministic block-reduced
    `grad_q_eff` in a single persistent-CTA Triton kernel with zero atomic contention.
  - Falls back cleanly to an exact analytic-backward PyTorch implementation on CPU/MPS or
    when `C > MAX_TRITON_C` or `D > 4096`.
"""

from __future__ import annotations

import torch

MAX_TRITON_C = 10

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return max(16, p)


def resolve_attnres_work_dtype(cands: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.dtype:
    """Canonical output/working dtype shared by Triton and PyTorch BlockAttnRes paths."""
    if cands[0].is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    dt = cands[0].dtype
    for c in cands[1:]:
        dt = torch.promote_types(dt, c.dtype)
    return dt


if _HAS_TRITON:

    @triton.jit
    def _attnres_fwd_kernel(
        Q_ptr,
        Out_ptr,
        W_ptr,
        R_ptr,
        L_ptr,
        B0_ptr,
        B1_ptr,
        B2_ptr,
        B3_ptr,
        B4_ptr,
        B5_ptr,
        B6_ptr,
        B7_ptr,
        B8_ptr,
        B9_ptr,
        N,
        D,
        eps,
        C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D
        D64 = tl.cast(D, tl.int64)
        inv_D = 1.0 / tl.cast(D, tl.float32)

        q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        for row in range(pid, N, n_progs):
            row64 = tl.cast(row, tl.int64)
            row_off = row64 * D64 + offs_d

            b0 = tl.load(B0_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            r0 = tl.rsqrt(tl.sum(b0 * b0, axis=0) * inv_D + eps)
            l0 = tl.sum(b0 * q, axis=0) * r0
            m = l0

            r1 = 0.0
            l1 = -1e30
            if C > 1:
                b1 = tl.load(B1_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r1 = tl.rsqrt(tl.sum(b1 * b1, axis=0) * inv_D + eps)
                l1 = tl.sum(b1 * q, axis=0) * r1
                m = tl.maximum(m, l1)

            r2 = 0.0
            l2 = -1e30
            if C > 2:
                b2 = tl.load(B2_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r2 = tl.rsqrt(tl.sum(b2 * b2, axis=0) * inv_D + eps)
                l2 = tl.sum(b2 * q, axis=0) * r2
                m = tl.maximum(m, l2)

            r3 = 0.0
            l3 = -1e30
            if C > 3:
                b3 = tl.load(B3_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r3 = tl.rsqrt(tl.sum(b3 * b3, axis=0) * inv_D + eps)
                l3 = tl.sum(b3 * q, axis=0) * r3
                m = tl.maximum(m, l3)

            r4 = 0.0
            l4 = -1e30
            if C > 4:
                b4 = tl.load(B4_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r4 = tl.rsqrt(tl.sum(b4 * b4, axis=0) * inv_D + eps)
                l4 = tl.sum(b4 * q, axis=0) * r4
                m = tl.maximum(m, l4)

            r5 = 0.0
            l5 = -1e30
            if C > 5:
                b5 = tl.load(B5_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r5 = tl.rsqrt(tl.sum(b5 * b5, axis=0) * inv_D + eps)
                l5 = tl.sum(b5 * q, axis=0) * r5
                m = tl.maximum(m, l5)

            r6 = 0.0
            l6 = -1e30
            if C > 6:
                b6 = tl.load(B6_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r6 = tl.rsqrt(tl.sum(b6 * b6, axis=0) * inv_D + eps)
                l6 = tl.sum(b6 * q, axis=0) * r6
                m = tl.maximum(m, l6)

            r7 = 0.0
            l7 = -1e30
            if C > 7:
                b7 = tl.load(B7_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r7 = tl.rsqrt(tl.sum(b7 * b7, axis=0) * inv_D + eps)
                l7 = tl.sum(b7 * q, axis=0) * r7
                m = tl.maximum(m, l7)

            r8 = 0.0
            l8 = -1e30
            if C > 8:
                b8 = tl.load(B8_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r8 = tl.rsqrt(tl.sum(b8 * b8, axis=0) * inv_D + eps)
                l8 = tl.sum(b8 * q, axis=0) * r8
                m = tl.maximum(m, l8)

            r9 = 0.0
            l9 = -1e30
            if C > 9:
                b9 = tl.load(B9_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
                r9 = tl.rsqrt(tl.sum(b9 * b9, axis=0) * inv_D + eps)
                l9 = tl.sum(b9 * q, axis=0) * r9
                m = tl.maximum(m, l9)

            e0 = tl.exp(l0 - m)
            e1 = tl.exp(l1 - m) if C > 1 else 0.0
            e2 = tl.exp(l2 - m) if C > 2 else 0.0
            e3 = tl.exp(l3 - m) if C > 3 else 0.0
            e4 = tl.exp(l4 - m) if C > 4 else 0.0
            e5 = tl.exp(l5 - m) if C > 5 else 0.0
            e6 = tl.exp(l6 - m) if C > 6 else 0.0
            e7 = tl.exp(l7 - m) if C > 7 else 0.0
            e8 = tl.exp(l8 - m) if C > 8 else 0.0
            e9 = tl.exp(l9 - m) if C > 9 else 0.0
            inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9)

            w0 = e0 * inv_s
            w1 = e1 * inv_s
            w2 = e2 * inv_s
            w3 = e3 * inv_s
            w4 = e4 * inv_s
            w5 = e5 * inv_s
            w6 = e6 * inv_s
            w7 = e7 * inv_s
            w8 = e8 * inv_s
            w9 = e9 * inv_s

            meta_base = row64 * C
            tl.store(W_ptr + meta_base + 0, w0)
            tl.store(R_ptr + meta_base + 0, r0)
            tl.store(L_ptr + meta_base + 0, l0)
            out = w0 * tl.load(B0_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)

            if C > 1:
                tl.store(W_ptr + meta_base + 1, w1)
                tl.store(R_ptr + meta_base + 1, r1)
                tl.store(L_ptr + meta_base + 1, l1)
                out += w1 * tl.load(B1_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 2:
                tl.store(W_ptr + meta_base + 2, w2)
                tl.store(R_ptr + meta_base + 2, r2)
                tl.store(L_ptr + meta_base + 2, l2)
                out += w2 * tl.load(B2_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 3:
                tl.store(W_ptr + meta_base + 3, w3)
                tl.store(R_ptr + meta_base + 3, r3)
                tl.store(L_ptr + meta_base + 3, l3)
                out += w3 * tl.load(B3_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 4:
                tl.store(W_ptr + meta_base + 4, w4)
                tl.store(R_ptr + meta_base + 4, r4)
                tl.store(L_ptr + meta_base + 4, l4)
                out += w4 * tl.load(B4_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 5:
                tl.store(W_ptr + meta_base + 5, w5)
                tl.store(R_ptr + meta_base + 5, r5)
                tl.store(L_ptr + meta_base + 5, l5)
                out += w5 * tl.load(B5_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 6:
                tl.store(W_ptr + meta_base + 6, w6)
                tl.store(R_ptr + meta_base + 6, r6)
                tl.store(L_ptr + meta_base + 6, l6)
                out += w6 * tl.load(B6_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 7:
                tl.store(W_ptr + meta_base + 7, w7)
                tl.store(R_ptr + meta_base + 7, r7)
                tl.store(L_ptr + meta_base + 7, l7)
                out += w7 * tl.load(B7_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 8:
                tl.store(W_ptr + meta_base + 8, w8)
                tl.store(R_ptr + meta_base + 8, r8)
                tl.store(L_ptr + meta_base + 8, l8)
                out += w8 * tl.load(B8_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
            if C > 9:
                tl.store(W_ptr + meta_base + 9, w9)
                tl.store(R_ptr + meta_base + 9, r9)
                tl.store(L_ptr + meta_base + 9, l9)
                out += w9 * tl.load(B9_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)

            tl.store(Out_ptr + row_off, out.to(Out_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _attnres_bwd_kernel(
        Q_ptr,
        GOut_ptr,
        W_ptr,
        R_ptr,
        L_ptr,
        DQ_part_ptr,
        B0_ptr,
        B1_ptr,
        B2_ptr,
        B3_ptr,
        B4_ptr,
        B5_ptr,
        B6_ptr,
        B7_ptr,
        B8_ptr,
        B9_ptr,
        GB0_ptr,
        GB1_ptr,
        GB2_ptr,
        GB3_ptr,
        GB4_ptr,
        GB5_ptr,
        GB6_ptr,
        GB7_ptr,
        GB8_ptr,
        GB9_ptr,
        N,
        D,
        C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid64 = tl.cast(pid, tl.int64)
        n_progs = tl.num_programs(0)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D
        D64 = tl.cast(D, tl.int64)
        inv_D = 1.0 / tl.cast(D, tl.float32)
        out_ty = GB0_ptr.dtype.element_ty

        q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for row in range(pid, N, n_progs):
            row64 = tl.cast(row, tl.int64)
            row_off = row64 * D64 + offs_d
            meta_base = row64 * C
            g = tl.load(GOut_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)

            w0 = tl.load(W_ptr + meta_base + 0)
            gw0 = tl.sum(g * tl.load(B0_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
            dot_wgw = w0 * gw0

            w1 = 0.0
            gw1 = 0.0
            if C > 1:
                w1 = tl.load(W_ptr + meta_base + 1)
                gw1 = tl.sum(g * tl.load(B1_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w1 * gw1
            w2 = 0.0
            gw2 = 0.0
            if C > 2:
                w2 = tl.load(W_ptr + meta_base + 2)
                gw2 = tl.sum(g * tl.load(B2_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w2 * gw2
            w3 = 0.0
            gw3 = 0.0
            if C > 3:
                w3 = tl.load(W_ptr + meta_base + 3)
                gw3 = tl.sum(g * tl.load(B3_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w3 * gw3
            w4 = 0.0
            gw4 = 0.0
            if C > 4:
                w4 = tl.load(W_ptr + meta_base + 4)
                gw4 = tl.sum(g * tl.load(B4_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w4 * gw4
            w5 = 0.0
            gw5 = 0.0
            if C > 5:
                w5 = tl.load(W_ptr + meta_base + 5)
                gw5 = tl.sum(g * tl.load(B5_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w5 * gw5
            w6 = 0.0
            gw6 = 0.0
            if C > 6:
                w6 = tl.load(W_ptr + meta_base + 6)
                gw6 = tl.sum(g * tl.load(B6_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w6 * gw6
            w7 = 0.0
            gw7 = 0.0
            if C > 7:
                w7 = tl.load(W_ptr + meta_base + 7)
                gw7 = tl.sum(g * tl.load(B7_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w7 * gw7
            w8 = 0.0
            gw8 = 0.0
            if C > 8:
                w8 = tl.load(W_ptr + meta_base + 8)
                gw8 = tl.sum(g * tl.load(B8_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w8 * gw8
            w9 = 0.0
            gw9 = 0.0
            if C > 9:
                w9 = tl.load(W_ptr + meta_base + 9)
                gw9 = tl.sum(g * tl.load(B9_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32), axis=0)
                dot_wgw += w9 * gw9

            gl0 = w0 * (gw0 - dot_wgw)
            r0 = tl.load(R_ptr + meta_base + 0)
            l0 = tl.load(L_ptr + meta_base + 0)
            u0 = tl.load(B0_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r0
            dq_acc += gl0 * u0
            tl.store(GB0_ptr + row_off, (w0 * g + (gl0 * r0) * (q - (l0 * inv_D) * u0)).to(out_ty), mask=mask_d)

            if C > 1:
                gl1 = w1 * (gw1 - dot_wgw)
                r1 = tl.load(R_ptr + meta_base + 1)
                l1 = tl.load(L_ptr + meta_base + 1)
                u1 = tl.load(B1_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r1
                dq_acc += gl1 * u1
                tl.store(GB1_ptr + row_off, (w1 * g + (gl1 * r1) * (q - (l1 * inv_D) * u1)).to(out_ty), mask=mask_d)
            if C > 2:
                gl2 = w2 * (gw2 - dot_wgw)
                r2 = tl.load(R_ptr + meta_base + 2)
                l2 = tl.load(L_ptr + meta_base + 2)
                u2 = tl.load(B2_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r2
                dq_acc += gl2 * u2
                tl.store(GB2_ptr + row_off, (w2 * g + (gl2 * r2) * (q - (l2 * inv_D) * u2)).to(out_ty), mask=mask_d)
            if C > 3:
                gl3 = w3 * (gw3 - dot_wgw)
                r3 = tl.load(R_ptr + meta_base + 3)
                l3 = tl.load(L_ptr + meta_base + 3)
                u3 = tl.load(B3_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r3
                dq_acc += gl3 * u3
                tl.store(GB3_ptr + row_off, (w3 * g + (gl3 * r3) * (q - (l3 * inv_D) * u3)).to(out_ty), mask=mask_d)
            if C > 4:
                gl4 = w4 * (gw4 - dot_wgw)
                r4 = tl.load(R_ptr + meta_base + 4)
                l4 = tl.load(L_ptr + meta_base + 4)
                u4 = tl.load(B4_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r4
                dq_acc += gl4 * u4
                tl.store(GB4_ptr + row_off, (w4 * g + (gl4 * r4) * (q - (l4 * inv_D) * u4)).to(out_ty), mask=mask_d)
            if C > 5:
                gl5 = w5 * (gw5 - dot_wgw)
                r5 = tl.load(R_ptr + meta_base + 5)
                l5 = tl.load(L_ptr + meta_base + 5)
                u5 = tl.load(B5_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r5
                dq_acc += gl5 * u5
                tl.store(GB5_ptr + row_off, (w5 * g + (gl5 * r5) * (q - (l5 * inv_D) * u5)).to(out_ty), mask=mask_d)
            if C > 6:
                gl6 = w6 * (gw6 - dot_wgw)
                r6 = tl.load(R_ptr + meta_base + 6)
                l6 = tl.load(L_ptr + meta_base + 6)
                u6 = tl.load(B6_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r6
                dq_acc += gl6 * u6
                tl.store(GB6_ptr + row_off, (w6 * g + (gl6 * r6) * (q - (l6 * inv_D) * u6)).to(out_ty), mask=mask_d)
            if C > 7:
                gl7 = w7 * (gw7 - dot_wgw)
                r7 = tl.load(R_ptr + meta_base + 7)
                l7 = tl.load(L_ptr + meta_base + 7)
                u7 = tl.load(B7_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r7
                dq_acc += gl7 * u7
                tl.store(GB7_ptr + row_off, (w7 * g + (gl7 * r7) * (q - (l7 * inv_D) * u7)).to(out_ty), mask=mask_d)
            if C > 8:
                gl8 = w8 * (gw8 - dot_wgw)
                r8 = tl.load(R_ptr + meta_base + 8)
                l8 = tl.load(L_ptr + meta_base + 8)
                u8 = tl.load(B8_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r8
                dq_acc += gl8 * u8
                tl.store(GB8_ptr + row_off, (w8 * g + (gl8 * r8) * (q - (l8 * inv_D) * u8)).to(out_ty), mask=mask_d)
            if C > 9:
                gl9 = w9 * (gw9 - dot_wgw)
                r9 = tl.load(R_ptr + meta_base + 9)
                l9 = tl.load(L_ptr + meta_base + 9)
                u9 = tl.load(B9_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32) * r9
                dq_acc += gl9 * u9
                tl.store(GB9_ptr + row_off, (w9 * g + (gl9 * r9) * (q - (l9 * inv_D) * u9)).to(out_ty), mask=mask_d)

        tl.store(DQ_part_ptr + pid64 * D64 + offs_d, dq_acc, mask=mask_d)


class _FusedAttnResTritonFn(torch.autograd.Function):
    """Autograd bridge for fused Triton BlockAttnRes."""

    @staticmethod
    def forward(ctx, q_eff: torch.Tensor, eps: float, *cands: torch.Tensor) -> torch.Tensor:
        C = len(cands)
        orig_shape = cands[0].shape
        D = orig_shape[-1]
        if D <= 0:
            raise ValueError(f"BlockAttnRes hidden dim D must be positive, got {D}")
        N = cands[0].numel() // D
        device = cands[0].device
        orig_dtypes = tuple(c.dtype for c in cands)
        work_dtype = resolve_attnres_work_dtype(cands)

        q_f32 = q_eff.contiguous().to(torch.float32)
        if N == 0:
            out = torch.empty(orig_shape, device=device, dtype=work_dtype)
            empty_meta = torch.empty((0, C), device=device, dtype=torch.float32)
            ctx.save_for_backward(q_f32, empty_meta, empty_meta, empty_meta, *cands)
            ctx.orig_shape = orig_shape
            ctx.orig_dtypes = orig_dtypes
            ctx.work_dtype = work_dtype
            ctx.q_dtype = q_eff.dtype
            return out

        flat_cands = tuple(
            (c if c.dtype == work_dtype else c.to(work_dtype)).contiguous().view(N, D) for c in cands
        )
        out = torch.empty((N, D), device=device, dtype=work_dtype)
        W = torch.empty((N, C), device=device, dtype=torch.float32)
        R = torch.empty((N, C), device=device, dtype=torch.float32)
        L = torch.empty((N, C), device=device, dtype=torch.float32)

        ptrs = list(flat_cands) + [flat_cands[0]] * (MAX_TRITON_C - C)
        block_d = _next_pow2(D)
        n_progs = min(N, 256)
        _attnres_fwd_kernel[(n_progs,)](
            q_f32, out, W, R, L,
            ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4],
            ptrs[5], ptrs[6], ptrs[7], ptrs[8], ptrs[9],
            N, D, float(eps),
            C=C, BLOCK_D=block_d,
            num_warps=4 if block_d <= 512 else 8,
        )
        ctx.save_for_backward(q_f32, W, R, L, *flat_cands)
        ctx.orig_shape = orig_shape
        ctx.orig_dtypes = orig_dtypes
        ctx.work_dtype = work_dtype
        ctx.q_dtype = q_eff.dtype
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        q_f32, W, R, L = saved[0], saved[1], saved[2], saved[3]
        flat_cands = saved[4:]
        C = len(flat_cands)
        orig_shape = ctx.orig_shape
        D = orig_shape[-1]
        N = grad_out.numel() // D
        device = flat_cands[0].device

        if N == 0:
            grad_q = torch.zeros_like(q_f32, dtype=ctx.q_dtype)
            grad_cands = tuple(torch.empty(orig_shape, device=device, dtype=dt) for dt in ctx.orig_dtypes)
            return (grad_q, None, *grad_cands)

        # Keep full precision of grad_out (kernel casts to fp32); write gb in fp32 if any input was fp32.
        g_flat = grad_out.contiguous().view(N, D)
        gb_dtype = torch.float32 if any(dt == torch.float32 for dt in ctx.orig_dtypes) else ctx.work_dtype
        gb_list = [torch.empty((N, D), device=device, dtype=gb_dtype) for _ in range(C)]
        n_progs = min(N, 256)
        dq_part = torch.empty((n_progs, D), device=device, dtype=torch.float32)

        b_ptrs = list(flat_cands) + [flat_cands[0]] * (MAX_TRITON_C - C)
        gb_ptrs = gb_list + [gb_list[0]] * (MAX_TRITON_C - C)
        block_d = _next_pow2(D)
        _attnres_bwd_kernel[(n_progs,)](
            q_f32, g_flat, W, R, L, dq_part,
            b_ptrs[0], b_ptrs[1], b_ptrs[2], b_ptrs[3], b_ptrs[4],
            b_ptrs[5], b_ptrs[6], b_ptrs[7], b_ptrs[8], b_ptrs[9],
            gb_ptrs[0], gb_ptrs[1], gb_ptrs[2], gb_ptrs[3], gb_ptrs[4],
            gb_ptrs[5], gb_ptrs[6], gb_ptrs[7], gb_ptrs[8], gb_ptrs[9],
            N, D,
            C=C, BLOCK_D=block_d,
            num_warps=4 if block_d <= 512 else 8,
        )
        grad_q = dq_part.sum(dim=0).to(ctx.q_dtype)
        grad_cands = tuple(gb.view(orig_shape).to(dt) for gb, dt in zip(gb_list, ctx.orig_dtypes))
        return (grad_q, None, *grad_cands)


class _FusedAttnResPyTorchFn(torch.autograd.Function):
    """Exact analytic-backward PyTorch fallback mirroring the Triton algorithm."""

    @staticmethod
    def forward(ctx, q_eff: torch.Tensor, eps: float, *cands: torch.Tensor) -> torch.Tensor:
        orig_shape = cands[0].shape
        D = orig_shape[-1]
        if D <= 0:
            raise ValueError(f"BlockAttnRes hidden dim D must be positive, got {D}")
        work_dtype = resolve_attnres_work_dtype(cands)
        acc_dtype = torch.promote_types(q_eff.dtype, torch.float32)
        for c in cands:
            acc_dtype = torch.promote_types(acc_dtype, c.dtype)

        q = q_eff.to(acc_dtype)
        inv_rms_list = []
        logits_list = []
        for c in cands:
            cf = c.to(acc_dtype)
            r = torch.rsqrt((cf * cf).mean(dim=-1, keepdim=True) + eps)
            l = (cf * q).sum(dim=-1, keepdim=True) * r
            inv_rms_list.append(r)
            logits_list.append(l)
        logits = torch.cat(logits_list, dim=-1)
        weights = torch.softmax(logits, dim=-1)
        inv_rms = torch.cat(inv_rms_list, dim=-1)

        out = cands[0].to(acc_dtype) * weights[..., 0:1]
        for i in range(1, len(cands)):
            out = out + cands[i].to(acc_dtype) * weights[..., i : i + 1]

        ctx.save_for_backward(q, weights, inv_rms, logits, *cands)
        ctx.q_dtype = q_eff.dtype
        return out.to(work_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        q, weights, inv_rms, logits = saved[0], saved[1], saved[2], saved[3]
        cands = saved[4:]
        acc_dtype = q.dtype
        D = q.numel()
        inv_D = 1.0 / float(D)
        g = grad_out.to(acc_dtype)

        if grad_out.numel() == 0:
            grad_q = torch.zeros_like(q, dtype=ctx.q_dtype)
            grad_cands = tuple(torch.empty_like(c) for c in cands)
            return (grad_q, None, *grad_cands)

        gw_list = [(g * c.to(acc_dtype)).sum(dim=-1, keepdim=True) for c in cands]
        gw = torch.cat(gw_list, dim=-1)
        dot_wgw = (weights * gw).sum(dim=-1, keepdim=True)
        g_logits = weights * (gw - dot_wgw)

        grad_q = torch.zeros_like(q)
        grad_cands = []
        reduce_dims = tuple(range(g.ndim - 1))
        for i, c in enumerate(cands):
            w_i = weights[..., i : i + 1]
            r_i = inv_rms[..., i : i + 1]
            l_i = logits[..., i : i + 1]
            gl_i = g_logits[..., i : i + 1]
            u_i = c.to(acc_dtype) * r_i
            contrib_q = gl_i * u_i
            grad_q = grad_q + (contrib_q.sum(dim=reduce_dims) if reduce_dims else contrib_q)
            gb_i = w_i * g + (gl_i * r_i) * (q - (l_i * inv_D) * u_i)
            grad_cands.append(gb_i.to(c.dtype))

        return (grad_q.to(ctx.q_dtype), None, *grad_cands)


def fused_block_attnres(
    q_eff: torch.Tensor,
    candidates: list[torch.Tensor],
    *,
    eps: float = 1e-6,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Compute fused BlockAttnRes over `candidates` using Triton on CUDA or exact fallback on CPU."""
    C = len(candidates)
    if C == 1:
        return candidates[0]
    shape0 = candidates[0].shape
    for c in candidates[1:]:
        if c.shape != shape0:
            raise ValueError(f"BlockAttnRes candidate shape mismatch: {shape0} vs {c.shape}")
    D = shape0[-1]
    if D <= 0:
        raise ValueError(f"BlockAttnRes hidden dim D must be positive, got {D}")
    work_dtype = resolve_attnres_work_dtype(candidates)
    use_triton = (
        (not force_pytorch)
        and _HAS_TRITON
        and q_eff.is_cuda
        and all(c.is_cuda for c in candidates)
        and C <= MAX_TRITON_C
        and D <= 4096
        and work_dtype in (torch.bfloat16, torch.float16, torch.float32)
    )
    if use_triton:
        return _FusedAttnResTritonFn.apply(q_eff, eps, *candidates)
    return _FusedAttnResPyTorchFn.apply(q_eff, eps, *candidates)
