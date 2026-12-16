"""Locked Baseline 2: JEPA-Style Latent Predictive World Model.

Implements a genuine Joint Embedding Predictive Architecture (JEPA):
  - Context encoder + slow EMA target encoder (stop-grad)
  - Causal latent predictor (GRU dynamics predicting next abstract embedding z_{t+1})
  - Variance-regularized latent prediction loss (prevents representation collapse)
  - Lightweight readout head mapping predicted/current latent state to action/value symbols.
"""

from __future__ import annotations

import copy
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss


class JEPAWorldBaseline(BaseArchitecture):
    name = "JEPA-WorldModel (EMA-Latent)"
    paradigm = "Baseline: Latent-Predictive JEPA"

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model  # 96
        self.d_latent = d

        # Online context encoder
        self.ctx_emb = nn.Embedding(cfg.vocab_size, d)
        self.ctx_enc = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Target encoder (EMA of online encoder; frozen to backprop)
        self.tgt_emb = copy.deepcopy(self.ctx_emb)
        self.tgt_enc = copy.deepcopy(self.ctx_enc)
        for p in list(self.tgt_emb.parameters()) + list(self.tgt_enc.parameters()):
            p.requires_grad_(False)

        # Latent world dynamics & predictor (predicts z_{t+1} in abstract latent space)
        self.dynamics = nn.GRUCell(d, d)
        self.dynamics2 = nn.GRUCell(d, d)
        self.latent_predictor = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
        )

        # Readout head from latent state to output symbol
        self.readout = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, cfg.vocab_size),
        )
        self.ema_decay = 0.99

    @torch.no_grad()
    def _update_ema(self) -> None:
        for p_o, p_t in zip(self.ctx_emb.parameters(), self.tgt_emb.parameters()):
            p_t.data.mul_(self.ema_decay).add_(p_o.data, alpha=1.0 - self.ema_decay)
        for p_o, p_t in zip(self.ctx_enc.parameters(), self.tgt_enc.parameters()):
            p_t.data.mul_(self.ema_decay).add_(p_o.data, alpha=1.0 - self.ema_decay)

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        h1 = torch.zeros(batch_size, self.d_latent, device=device)
        h2 = torch.zeros(batch_size, self.d_latent, device=device)
        return (h1, h2)

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        h1, h2 = state
        z_in = self.ctx_enc(self.ctx_emb(token))
        h1_new = self.dynamics(z_in, h1)
        h2_new = self.dynamics2(h1_new + z_in, h2)
        logits = self.readout(h2_new)
        return logits, (h1_new, h2_new), {"compute_steps": 1.0}

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        B, L = tokens.shape
        device = tokens.device
        if state is None:
            state = self.init_state(B, device)
        h1, h2 = state

        z_seq = self.ctx_enc(self.ctx_emb(tokens))  # [B, L, D]
        hs = []
        for t in range(L):
            h1 = self.dynamics(z_seq[:, t], h1)
            h2 = self.dynamics2(h1 + z_seq[:, t], h2)
            hs.append(h2)
        h_all = torch.stack(hs, dim=1)  # [B, L, D]
        logits = self.readout(h_all)

        info: dict[str, Any] = {"compute_steps": 1.0}
        if self.training and L > 1:
            # JEPA latent prediction loss: predict EMA target embedding of token_{t+1} from h_all[:, t]
            with torch.no_grad():
                z_tgt = self.tgt_enc(self.tgt_emb(tokens[:, 1:]))  # [B, L-1, D]
                z_tgt = F.layer_norm(z_tgt, (self.d_latent,))
            z_pred = F.layer_norm(self.latent_predictor(h_all[:, :-1]), (self.d_latent,))
            jepa_mse = F.mse_loss(z_pred, z_tgt)
            # Variance regularization (VICReg-style anti-collapse)
            std = torch.sqrt(z_pred.var(dim=0) + 1e-4)
            var_loss = F.relu(1.0 - std).mean()
            info["aux_loss"] = 0.25 * jepa_mse + 0.05 * var_loss

        return logits, (h1, h2), info

    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        feedback: Optional[torch.Tensor] = None,
    ) -> float:
        loss = super().train_batch(tokens, targets, mask, optimizer, feedback=feedback)
        self._update_ema()
        return loss


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return JEPAWorldBaseline(cfg)
