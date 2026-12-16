"""NEXUS-5 Fusion: Cross-Layer Value-Residual (v_0) + Batched 3-Channel Dual-K & Q Latch (+ Optional Bounded Novelty).

Unifies the two winning orthogonal innovations from the NEXUS-5 Arena:
  - From NEXUS-5A (`-0.0281 bpb` at L=128, `BugFix=1.000`):
      Dual-Timescale Event-Gated Key-Latch (`k_fast` bias `+0.8`, `k_slow` bias `-1.2`, direct-first
      3-way softmax key blend `[+1.2, -0.4, -0.8]`) + optional bounded novelty write modulation.
  - From NEXUS-5B (`-0.0284 bpb` at 8x OOD L=1024, `BugFix=1.000`, `max_gn=9.74`):
      Cross-Layer Value-Residual (`v_0` skip from first memory block into all deeper memory blocks)
      + Event-Gated Query-Latch (`q_latch`, `q_blend_bias_init=-1.5`).

Efficiency & Hardware Design:
  - Batches all 3 latch channels `[k_fast, k_slow, q_latch]` into ONE single `fast_gated_latch`
    call along the head axis (`3*H`), minimizing MPS/CUDA kernel launches.
  - 100% Triton-FLA CUDA compatible via `fast_chunkwise_deltanet` (no `_torus_unit`).
  - Strictly O(1) recurrent state per memory layer: `(S, conv_buf, k_fast, k_slow, q_latch)`.
  - Zero-bloat param routing: `gates_proj`, `conv_w`, `conv_b`, `v_resid_logit`, `nov_scale`
    automatically route to AdamW under `MuonAdamW`; 2D hidden matrices route to Muon.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss
from rung1.baselines_2026.gated_deltanet import RMSNorm
from rung15.fast_ops import fast_causal_conv4, fast_chunkwise_deltanet, fast_gated_latch
from rung15.models import ALiBiQKNormBlock, _middle_hybrid_attn_indices


class NEXUS5FusionBlock(nn.Module):
    """4-tap SiLU Conv + V-Residual (`v_0`) + Batched 3-Channel (Dual-K + Q) Latch + WY/FLA DeltaNet."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 32,
        use_v_resid: bool = True,
        use_novelty: bool = False,
        lam_fast_bias_init: float = 0.8,
        lam_slow_bias_init: float = -1.2,
        w_k_bias_init: tuple[float, float, float] = (1.2, -0.4, -0.8),
        q_blend_bias_init: float = -1.5,
        v_resid_bias_init: float = -1.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.use_v_resid = use_v_resid
        self.use_novelty = use_novelty
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        with torch.no_grad():
            self.qkv_proj.weight[self.k_total : 2 * self.k_total].copy_(self.qkv_proj.weight[: self.k_total])

        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        # Gates: [alpha (H), beta (H), lam_fast (H), lam_slow (H), lam_q (H), q_blend (H), w_k (3*H)] = 9*H
        self.gates_proj = nn.Linear(d_model, 9 * n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj.bias[0 * n_heads : 1 * n_heads].fill_(3.0)
            self.gates_proj.bias[1 * n_heads : 2 * n_heads].fill_(-0.5)
            self.gates_proj.bias[2 * n_heads : 3 * n_heads].fill_(lam_fast_bias_init)
            self.gates_proj.bias[3 * n_heads : 4 * n_heads].fill_(lam_slow_bias_init)
            self.gates_proj.bias[4 * n_heads : 5 * n_heads].fill_(0.0)
            self.gates_proj.bias[5 * n_heads : 6 * n_heads].fill_(q_blend_bias_init)
            w_bias = self.gates_proj.bias[6 * n_heads : 9 * n_heads].view(n_heads, 3)
            w_bias[:, 0].fill_(w_k_bias_init[0])
            w_bias[:, 1].fill_(w_k_bias_init[1])
            w_bias[:, 2].fill_(w_k_bias_init[2])

        if use_v_resid:
            self.v_resid_logit = nn.Parameter(torch.full((n_heads,), float(v_resid_bias_init)))
        if use_novelty:
            self.nov_scale = nn.Parameter(torch.zeros(n_heads))

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        k_fast = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        k_slow = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        q_latch = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        return (S, conv_buf, k_fast, k_slow, q_latch)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        B, L, _ = x.shape
        H = self.n_heads
        S, conv_buf, k_fast_init, k_slow_init, q_latch_init = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q_raw, k_raw, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q_raw = F.normalize(q_raw.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k_raw = F.normalize(k_raw.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v_raw = v_raw.view(B, L, H, self.d_v).transpose(1, 2)

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0
        else:
            v = v_raw

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[..., 0 * H : 1 * H]).transpose(1, 2)
        beta_raw = gates[..., 1 * H : 2 * H].transpose(1, 2)
        lam_tri = torch.sigmoid(gates[..., 2 * H : 5 * H]).transpose(1, 2)  # [B, 3*H, L] = [fast, slow, q]
        q_blend = torch.sigmoid(gates[..., 5 * H : 6 * H]).transpose(1, 2)  # [B, H, L]
        w_k = F.softmax(gates[..., 6 * H : 9 * H].view(B, L, H, 3), dim=-1).permute(0, 2, 1, 3)

        # Single batched zero-loop latch scan across all 3 channels: [k_fast, k_slow, q_latch]
        tri_in = torch.cat([k_raw, k_raw, q_raw], dim=1)                         # [B, 3*H, L, d_k]
        tri_init = torch.cat([k_fast_init, k_slow_init, q_latch_init], dim=1)    # [B, 3*H, d_k]
        if tri_init.dtype != tri_in.dtype:
            tri_init = tri_init.to(tri_in.dtype)
        tri_latched, tri_end = fast_gated_latch(tri_in, lam_tri, tri_init, chunk_size=max(64, self.chunk_size))
        tri_prev = torch.cat([tri_init.unsqueeze(2), tri_latched[:, :, :-1, :]], dim=2)
        k_prev_fast, k_prev_slow, q_prev = tri_prev.split(H, dim=1)
        k_fast_end, k_slow_end, q_latch_end = tri_end.split(H, dim=1)

        k_eff = F.normalize(
            w_k[..., 0:1] * k_raw + w_k[..., 1:2] * k_prev_fast + w_k[..., 2:3] * k_prev_slow,
            dim=-1,
            eps=1e-6,
        )
        q_eff = F.normalize(
            q_blend.unsqueeze(-1) * q_prev + (1.0 - q_blend).unsqueeze(-1) * q_raw,
            dim=-1,
            eps=1e-6,
        )

        if self.use_novelty:
            nov = torch.tanh(1.0 - (k_raw * k_prev_fast).sum(dim=-1)).detach()
            beta = torch.sigmoid(beta_raw + self.nov_scale.to(beta_raw.dtype).view(1, H, 1) * nov)
        else:
            beta = torch.sigmoid(beta_raw)

        if S.dtype != q_eff.dtype:
            S = S.to(q_eff.dtype)
        o, S_new = fast_chunkwise_deltanet(q_eff, k_eff, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_fast_end, k_slow_end, q_latch_end), v_raw

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        B = x.size(0)
        H = self.n_heads
        S, conv_buf, k_fast, k_slow, q_latch = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q_raw, k_raw, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q_raw = F.normalize(q_raw.view(B, H, self.d_k), dim=-1, eps=1e-6)
        k_raw = F.normalize(k_raw.view(B, H, self.d_k), dim=-1, eps=1e-6)
        v_raw = v_raw.view(B, H, self.d_v)

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0
        else:
            v = v_raw

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[:, 0 * H : 1 * H]).view(B, H, 1, 1)
        beta_raw = gates[:, 1 * H : 2 * H]
        lam_fast = torch.sigmoid(gates[:, 2 * H : 3 * H]).view(B, H, 1)
        lam_slow = torch.sigmoid(gates[:, 3 * H : 4 * H]).view(B, H, 1)
        lam_q = torch.sigmoid(gates[:, 4 * H : 5 * H]).view(B, H, 1)
        q_blend = torch.sigmoid(gates[:, 5 * H : 6 * H]).view(B, H, 1)
        w_k = F.softmax(gates[:, 6 * H : 9 * H].view(B, H, 3), dim=-1)

        if k_fast.dtype != k_raw.dtype:
            k_fast = k_fast.to(k_raw.dtype)
            k_slow = k_slow.to(k_raw.dtype)
            q_latch = q_latch.to(q_raw.dtype)

        k_eff = F.normalize(
            w_k[:, :, 0:1] * k_raw + w_k[:, :, 1:2] * k_fast + w_k[:, :, 2:3] * k_slow,
            dim=-1,
            eps=1e-6,
        )
        q_eff = F.normalize(q_blend * q_latch + (1.0 - q_blend) * q_raw, dim=-1, eps=1e-6)

        if self.use_novelty:
            nov = torch.tanh(1.0 - (k_raw * k_fast).sum(dim=-1)).detach()
            beta = torch.sigmoid(beta_raw + self.nov_scale.to(beta_raw.dtype).view(1, H) * nov).unsqueeze(-1)
        else:
            beta = torch.sigmoid(beta_raw).unsqueeze(-1)

        k_fast_new = (1.0 - lam_fast) * k_fast + lam_fast * k_raw
        k_slow_new = (1.0 - lam_slow) * k_slow + lam_slow * k_raw
        q_latch_new = (1.0 - lam_q) * q_latch + lam_q * q_raw

        if S.dtype != q_eff.dtype:
            S = S.to(q_eff.dtype)
        S_dec = alpha * S
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k_eff)
        S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k_eff, beta * (v - v_old))

        o = torch.einsum("bhkd,bhk->bhd", S_new, q_eff)
        o = self.head_norm(o).reshape(B, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_fast_new, k_slow_new, q_latch_new), v_raw


class NEXUS5Fusion(BaseArchitecture):
    """NEXUS-5 Fusion: 3:1 Hybrid-Slope Attention + Cross-Layer V-Residual + Batched Dual-K & Q Latch."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("chunk_size", 32))
        hybrid = bool(cfg.extra.get("hybrid", True))
        use_v_resid = bool(cfg.extra.get("use_v_resid", True))
        use_novelty = bool(cfg.extra.get("use_novelty", False))
        lam_fast_init = float(cfg.extra.get("lam_fast_bias_init", 0.8))
        lam_slow_init = float(cfg.extra.get("lam_slow_bias_init", -1.2))
        w_k_init = tuple(float(v) for v in cfg.extra.get("w_k_bias_init", (1.2, -0.4, -0.8)))
        q_blend_init = float(cfg.extra.get("q_blend_bias_init", -1.5))
        v_resid_init = float(cfg.extra.get("v_resid_bias_init", -1.5))

        self.d = d
        self.hybrid = hybrid
        self.name = str(cfg.extra.get("name", f"NEXUS-5-Fusion (nov={use_novelty})"))
        self.paradigm = "NEXUS-5: Cross-Layer V-Residual + Batched Dual-Timescale Key/Query Latch Hybrid"

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers) if hybrid else set()
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        seen_first_mem = False
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(ALiBiQKNormBlock(d, n_heads))
                self.block_types.append("attn")
            else:
                blk_vres = use_v_resid and seen_first_mem
                seen_first_mem = True
                blocks.append(
                    NEXUS5FusionBlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_v_resid=blk_vres,
                        use_novelty=use_novelty,
                        lam_fast_bias_init=lam_fast_init,
                        lam_slow_bias_init=lam_slow_init,
                        w_k_bias_init=w_k_init,
                        q_blend_bias_init=q_blend_init,
                        v_resid_bias_init=v_resid_init,
                    )
                )
                self.block_types.append("mem")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        layers = [
            None if bt == "attn" else blk.init_state(batch_size, device)
            for blk, bt in zip(self.blocks, self.block_types)
        ]
        return {"layers": layers, "pos": 0}

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        x = self.tok_emb(token)
        new_layers = []
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x3.squeeze(1)
            else:
                x, new_st, v_raw = blk.forward_step(x, st, v0=v0)
                if v0 is None:
                    v0 = v_raw
            new_layers.append(new_st)
        logits = self.lm_head(self.norm_f(x))
        return logits, {"layers": new_layers, "pos": state["pos"] + 1}, {"compute_steps": 1.0}

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        B, L = tokens.shape
        if state is not None and state["pos"] > 0 and self.hybrid:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        if state is None:
            state = self.init_state(B, tokens.device)
        x = self.tok_emb(tokens)
        new_layers = []
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x, new_st = blk.forward_parallel(x)
            else:
                x, new_st, v_raw = blk.forward_parallel(x, st, v0=v0)
                if v0 is None:
                    v0 = v_raw
            new_layers.append(new_st)
        logits = self.lm_head(self.norm_f(x))
        return logits, {"layers": new_layers, "pos": state["pos"] + L}, {"compute_steps": 1.0}

    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        feedback: Optional[torch.Tensor] = None,
    ) -> float:
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = self.forward_sequence(tokens, state=None)
        loss = masked_ce_loss(logits, targets, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach().item())


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return NEXUS5Fusion(cfg)
