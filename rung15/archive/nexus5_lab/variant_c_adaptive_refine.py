"""NEXUS-5C: Zero-Init Gated Residual-Stream Mix (x0-skip) + Lightweight 2-Tick Latent Refinement Head.

Builds directly on the locked winning `NEXUS-Latch-Hybrid (3:1)` backbone:
  - 3:1 middle-sandwiched Hybrid-Slope `ALiBiQKNormBlock` (half NoPE global + half gentle ALiBi)
  - Calibrated Event-Gated Key-Latch (`k_blend_bias_init=-1.2`) + 4-tap SiLU `fast_causal_conv4`
  - Exact `fast_chunkwise_deltanet` (100% Triton-FLA CUDA compatible; NO `_torus_unit`)

Two orthogonal, zero-init-safe architectural upgrades:
  1. **Learnable `x0` Skip-Connection Scaling + Logit Softcap (modded-nanogpt / Hyper-Connections inspired):**
     - Before each layer `l`, blends the residual stream with raw input embeddings:
       `x = lam_x[l] * x + lam_x0[l] * x0`, initialized `(lam_x=1.0, lam_x0=0.0)` so step 0 starts
       identically to `NEXUS-Latch-Hybrid`, while letting deep layers access raw token identity `x0`
       without gradient decay (zero extra FLOPs, `2 * n_layers` params).
     - Pairs with Gemma-2/3 / modded-nanogpt logit softcapping (`30.0 * tanh(logits / 30.0)`) to
       keep Muon+AdamW gradient norms ultra-clean across deep stacks.
  2. **Lightweight 2-Tick Iterative Latent Refinement Core (before `lm_head`):**
     - Strictly pointwise per position `t` (exact `step()` == `forward_sequence()` parity, zero
       sequential overhead, 100% Triton-FLA compatible trunk).
     - Applies 2 shared-weight gated SwiGLU refinement ticks after `norm_f`:
       `h_k = h_{k-1} + gate_k(h_{k-1}) * SwiGLU_shared(RMSNorm(h_{k-1}) + tick_emb[k])` for `k = 0, 1`,
       with zero-initialized residual projection (`w_down = 0`) and small staggered adaptive token gates
       so easy tokens pass straight through while hard tokens (bug-fix operators, rare identifiers)
       get 2 iterative latent thinking steps at ~2% extra compute and ~30K extra params (at `d=128`).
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


class NexusLatchBlock(nn.Module):
    """Locked winning NEXUS-Latch DeltaNet block (4-tap SiLU conv + Event-Gated Key-Latch + WY DeltaNet).

    100% Triton-FLA CUDA compatible via `fast_chunkwise_deltanet`; no `_torus_unit`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 32,
        k_blend_bias_init: float = -1.2,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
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

        self.gates_proj = nn.Linear(d_model, 4 * n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj.bias[:n_heads].fill_(3.0)                              # slow decay alpha ~ 0.95
            self.gates_proj.bias[n_heads : 2 * n_heads].fill_(-0.5)                # write strength beta
            self.gates_proj.bias[2 * n_heads : 3 * n_heads].fill_(0.0)             # lam_latch ~ 0.5
            self.gates_proj.bias[3 * n_heads : 4 * n_heads].fill_(k_blend_bias_init)  # calibrated direct-first

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        k_latch = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        return (S, conv_buf, k_latch)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, L, _ = x.shape
        S, conv_buf, k_latch_init = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q, k_raw, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, L, self.n_heads, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k_raw = F.normalize(k_raw.view(B, L, self.n_heads, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_v).transpose(1, 2)

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[..., : self.n_heads]).transpose(1, 2)
        beta = torch.sigmoid(gates[..., self.n_heads : 2 * self.n_heads]).transpose(1, 2)
        lam = torch.sigmoid(gates[..., 2 * self.n_heads : 3 * self.n_heads]).transpose(1, 2)
        k_blend = torch.sigmoid(gates[..., 3 * self.n_heads : 4 * self.n_heads]).transpose(1, 2)

        k_latched, k_latch_end = fast_gated_latch(k_raw, lam, k_latch_init, chunk_size=max(64, self.chunk_size))
        k_prev = torch.cat([k_latch_init.unsqueeze(2), k_latched[:, :, :-1, :]], dim=2)
        k_eff = F.normalize(
            k_blend.unsqueeze(-1) * k_prev + (1.0 - k_blend).unsqueeze(-1) * k_raw,
            dim=-1,
            eps=1e-6,
        )

        o, S_new = fast_chunkwise_deltanet(q, k_eff, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_latch_end)

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B = x.size(0)
        S, conv_buf, k_latch = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q, k_raw, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        k_raw = F.normalize(k_raw.view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        v = v.view(B, self.n_heads, self.d_v)

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[:, : self.n_heads]).view(B, self.n_heads, 1, 1)
        beta = torch.sigmoid(gates[:, self.n_heads : 2 * self.n_heads]).view(B, self.n_heads, 1)
        lam = torch.sigmoid(gates[:, 2 * self.n_heads : 3 * self.n_heads]).view(B, self.n_heads, 1)
        k_blend = torch.sigmoid(gates[:, 3 * self.n_heads : 4 * self.n_heads]).view(B, self.n_heads, 1)

        k_eff = F.normalize(k_blend * k_latch + (1.0 - k_blend) * k_raw, dim=-1, eps=1e-6)
        k_latch_new = (1.0 - lam) * k_latch + lam * k_raw

        S_dec = alpha * S
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k_eff)
        S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k_eff, beta * (v - v_old))

        o = torch.einsum("bhkd,bhk->bhd", S_new, q)
        o = self.head_norm(o).reshape(B, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_latch_new)


class LatentRefinementCore(nn.Module):
    """Pointwise 2-tick shared-weight gated SwiGLU latent refinement core (applied after `norm_f`).

    Update rule (strictly pointwise per token position `t`):
        h_k = h_{k-1} + gate_k(h_{k-1}) * SwiGLU_shared(RMSNorm(h_{k-1}) + tick_emb[k])

    Initialization guarantees:
      - `w_down` is zero-initialized -> exact identity at step 0 (`h_K == h_0`).
      - `gates_proj[k]` has small staggered bias (`-1.0, -1.5`) -> smooth non-zero gradient on step 1
        while biasing easy tokens toward low refinement and letting hard tokens open the gate.
      - `tick_emb` has small std `0.02` -> immediate symmetry breaking between ticks 0 and 1.
      - Parameter naming (`tick_emb`, `gates_proj`) routes 1D/scalar/embedding weights to AdamW and
        2D SwiGLU matrices (`w_gate`, `w_up`, `w_down`) to Muon under `MuonAdamW`.
    """

    def __init__(
        self,
        d_model: int,
        n_ticks: int = 2,
        refine_hidden: int = 80,
        gate_bias_init: float = -1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_ticks = n_ticks
        self.hidden = refine_hidden

        self.norm = RMSNorm(d_model)
        self.tick_emb = nn.Parameter(torch.randn(n_ticks, d_model) * 0.02)

        self.w_gate = nn.Linear(d_model, refine_hidden, bias=False)
        self.w_up = nn.Linear(d_model, refine_hidden, bias=False)
        self.w_down = nn.Linear(refine_hidden, d_model, bias=False)
        nn.init.zeros_(self.w_down.weight)

        self.gates_proj = nn.ModuleList([nn.Linear(d_model, 1, bias=True) for _ in range(n_ticks)])
        with torch.no_grad():
            for k, gp in enumerate(self.gates_proj):
                nn.init.normal_(gp.weight, mean=0.0, std=0.02)
                gp.bias.fill_(gate_bias_init - 0.5 * k)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for k in range(self.n_ticks):
            z = self.norm(h) + self.tick_emb[k]
            u = self.w_down(F.silu(self.w_gate(z)) * self.w_up(z))
            g = torch.sigmoid(self.gates_proj[k](h))
            h = h + g * u
        return h


class NEXUS5AdaptiveRefine(BaseArchitecture):
    """NEXUS-5C: NEXUS-Latch-Hybrid (3:1) + Learnable x0-Skip + Logit Softcap + 2-Tick Latent Refinement."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("chunk_size", 32))
        hybrid = bool(cfg.extra.get("hybrid", True))
        k_blend_init = float(cfg.extra.get("k_blend_bias_init", -1.2))
        n_refine_ticks = int(cfg.extra.get("n_refine_ticks", 2))
        logit_softcap = float(cfg.extra.get("logit_softcap", 30.0))

        self.d = d
        self.n_layers = n_layers
        self.hybrid = hybrid
        self.logit_softcap = logit_softcap
        self.name = str(cfg.extra.get("name", "NEXUS-5C (x0-Skip + Softcap + 2-Tick Latent Refine)"))
        self.paradigm = "NEXUS-5C: Zero-Init x0 Residual Mix + 2-Tick Pointwise Latent Refinement"

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Innovation 1: Learnable per-layer x0 skip-connection scaling (init: lam_x=1.0, lam_x0=0.0)
        self.lam_x = nn.Parameter(torch.ones(n_layers))
        self.lam_x0 = nn.Parameter(torch.zeros(n_layers))

        attn_indices = _middle_hybrid_attn_indices(n_layers) if hybrid else set()
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(ALiBiQKNormBlock(d, n_heads))
                self.block_types.append("attn")
            else:
                blocks.append(
                    NexusLatchBlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        k_blend_bias_init=k_blend_init,
                    )
                )
                self.block_types.append("mem")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d)

        # Innovation 2: Lightweight 2-tick iterative latent refinement core (~30K params at d=128)
        if "refine_hidden" in cfg.extra:
            refine_hidden = int(cfg.extra["refine_hidden"])
        else:
            refine_hidden = max(16, ((int(d * 5 / 8) + 7) // 8) * 8)
            # If the trunk fits inside cfg.max_params (e.g. Rung-0 500K anti-cheat at d=96) and the
            # refinement core would slightly exceed cfg.max_params, fit refine_hidden cleanly inside budget.
            base_params = sum(p.numel() for p in self.parameters())
            refine_fixed = d + n_refine_ticks * d + n_refine_ticks * (d + 1)
            full_refine = 3 * d * refine_hidden + refine_fixed
            if base_params + refine_fixed + 3 * d * 16 <= cfg.max_params < base_params + full_refine:
                avail = cfg.max_params - base_params - refine_fixed
                refine_hidden = max(16, ((avail // (3 * d)) // 8) * 8)

        self.refine = LatentRefinementCore(
            d_model=d,
            n_ticks=n_refine_ticks,
            refine_hidden=refine_hidden,
        )

        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def _project_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.refine(self.norm_f(x))
        logits = self.lm_head(h)
        if self.logit_softcap > 0.0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits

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
        x0 = self.tok_emb(token)
        x = x0
        new_layers = []
        for idx, (blk, bt, st) in enumerate(zip(self.blocks, self.block_types, state["layers"])):
            x = self.lam_x[idx] * x + self.lam_x0[idx] * x0
            if bt == "attn":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x3.squeeze(1)
            else:
                x, new_st = blk.forward_step(x, st)
            new_layers.append(new_st)
        logits = self._project_logits(x)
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
        x0 = self.tok_emb(tokens)
        x = x0
        new_layers = []
        for idx, (blk, bt, st) in enumerate(zip(self.blocks, self.block_types, state["layers"])):
            x = self.lam_x[idx] * x + self.lam_x0[idx] * x0
            if bt == "attn":
                x, new_st = blk.forward_parallel(x)
            else:
                x, new_st = blk.forward_parallel(x, st)
            new_layers.append(new_st)
        logits = self._project_logits(x)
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
    return NEXUS5AdaptiveRefine(cfg)
