"""Island D: Active Predictive-Coding & Surprise-Driven Episodic Consolidation Engine.

Core Post-LLM / Post-JEPA Paradigm:
  1. Real-Time Prediction Error ("Surprise") as a First-Class Computational Signal:
     - Top-down world predictor estimates next sensory embedding z_hat_t before observing z_t.
     - Computes precision-weighted prediction error e_t = z_t - z_hat_t and scalar surprise
       s_t = RMS(e_t)^2 at every step (train & inference), plus a local self-supervised
       predictive-coding auxiliary loss (stop-grad on LayerNorm'd sensory targets so
       representation collapse is impossible).
  2. Shared-Subspace Temporal-Pointer Multi-Port Delta-Rule Episodic Memory (O(1) State):
     - Fixed 4-step sensory echo window + shared canonical key subspace aligns memory writes
       and reads zero-shot across arbitrary temporal lags.
     - Fused 3-port addressing (2 simultaneous read ports + 1 write-old lookup in ONE BMM)
       over a coherent associative memory bank M_t in R^{B x d_k x d_v} with zero-decay
       unit-norm Delta-Rule overwrite -> exact single-step erasure/overwrite and lossless
       1000+ step ancient retention.
     - Surprise-modulated write gates + gated direct-copy/computed-value blending + learned
       Hopfield discrete-attractor snap preventing OOD state manifold drift.
  3. 2-Step Local Predictive-Coding SwiGLU Refinement (Unmixed Sensory & Episodic Residuals):
     - Shared-weight top-down/bottom-up predictive-coding energy minimization computing
       separate sensory residual (u_t - g_u(h)) and episodic memory residual (r_t - g_r(h)),
       refined via bilinear SwiGLU error-correction (Tick 1 in recurrence, Tick 2 before readout).
  4. Complementary Learning Systems (CLS) Surprise-Driven Online Consolidation:
     - Persistent pattern-separated Long-Term Episodic Consolidation Store (VSA-bound
       sensory + latent context keys) updated ONLY during online_update() on high-surprise
       errors while freezing slow neocortical weights -> instant novel-skill consolidation
       with zero catastrophic forgetting.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, detach_state


@torch.jit.script
def _jit_step_recurrence(
    h: torch.Tensor,
    M: torch.Tensor,
    z_t: torch.Tensor,
    k_lags4: torch.Tensor,
    u_t: torch.Tensor,
    u_ctrl_t: torch.Tensor,
    val_z_t: torch.Tensor,
    pred_z_prev: torch.Tensor,
    w_hpre: torch.Tensor,
    b_hpre: torch.Tensor,
    w_rproj: torch.Tensor,
    b_rproj: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor,
    b_hh: torch.Tensor,
    w_pcgen: torch.Tensor,
    b_pcgen: torch.Tensor,
    w_pcup: torch.Tensor,
    b_pcup: torch.Tensor,
    w_pcdown: torch.Tensor,
    b_pcdown: torch.Tensor,
    w_h1w: torch.Tensor,
    b_h1w: torch.Tensor,
    c_norm: torch.Tensor,
    attr_scale: torch.Tensor,
    err_prec: torch.Tensor,
    surprise_scale: torch.Tensor,
    gamma1: torch.Tensor,
    d: int,
    dk: int,
    dv: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """TorchScript-fused recurrent predictive-coding + fused 3-port Delta-Rule step."""
    B = z_t.size(0)

    # 1. Prior-state projection + Top-down sensory prediction & real-time surprise
    h_pre = F.linear(h, w_hpre, b_hpre)
    pred_h = h_pre[:, :d]
    k_ctx = h_pre[:, d : d + 3 * dk].view(B, 3, dk)
    ptr_h = h_pre[:, d + 3 * dk :]  # [B, 15]

    z_hat = pred_h + pred_z_prev
    err_t = z_t - z_hat
    pc_err_sq = (z_hat - z_t.detach()).pow(2).mean()
    s_t = (err_t * err_t).mean(dim=-1, keepdim=True)

    # 2. Fused 3-Port Temporal-Pointer Addressing: [read0, read1, write_addr] in ONE BMM!
    alpha_all = F.softmax((u_ctrl_t[:, :15] + ptr_h).view(B, 3, 5), dim=-1)
    Q_all = torch.bmm(alpha_all[:, :, :4], k_lags4) + alpha_all[:, :, 4:5] * k_ctx
    Q_all = F.normalize(Q_all, p=2.0, dim=-1, eps=1e-6)  # [B, 3, dk]

    R_all = torch.bmm(Q_all, M)  # [B, 3, dv] -> (r0, r1, v_old)
    r_t = F.linear(R_all[:, :2].reshape(B, 2 * dv), w_rproj, b_rproj)
    k_w = Q_all[:, 2]
    v_old = R_all[:, 2]

    # 3. Working belief + PC Tick 1 (unmixed sensory & episodic residuals via SwiGLU!)
    h0 = torch._VF.gru_cell(u_t + r_t + err_prec * err_t, h, w_ih, w_hh, b_ih, b_hh)
    gen1 = F.linear(h0, w_pcgen, b_pcgen)
    ab1 = F.linear(torch.cat([h0, u_t - gen1[:, :d], r_t - gen1[:, d:]], dim=-1), w_pcup, b_pcup)
    a1, b1 = ab1.chunk(2, dim=-1)
    h1 = h0 + gamma1 * F.linear(F.silu(a1) * b1, w_pcdown, b_pcdown)

    # 4. Surprise-Gated Zero-Decay Delta-Rule Write + Residual Hopfield Attractor Snap
    h1_w = F.linear(h1, w_h1w, b_h1w)
    beta = torch.sigmoid(u_ctrl_t[:, 15:16] + h1_w[:, :1] + surprise_scale * s_t)
    g_copy = torch.sigmoid(h1_w[:, 1 + dv : 2 + dv])
    v_raw = (1.0 - g_copy) * h1_w[:, 1 : 1 + dv] + g_copy * val_z_t
    v_unit = F.normalize(v_raw, p=2.0, dim=-1, eps=1e-6)
    v_snap = torch.matmul(F.softmax(4.0 * torch.matmul(v_unit, c_norm.t()), dim=-1), c_norm)
    v_w = F.layer_norm(v_raw + attr_scale * v_snap, [dv])

    M_new = M + torch.bmm((beta * k_w).unsqueeze(2), (v_w - v_old).unsqueeze(1))
    return h1, M_new, r_t, pc_err_sq


@torch.jit.script
def _jit_full_step(
    token: torch.Tensor,
    h: torch.Tensor,
    M: torch.Tensor,
    pred_z_prev: torch.Tensor,
    e_hist: torch.Tensor,
    k_hist: torch.Tensor,
    prev_toks: torch.Tensor,
    emb_w: torch.Tensor,
    enc_ln_w: torch.Tensor,
    enc_ln_b: torch.Tensor,
    w_sens: torch.Tensor,
    w_echo: torch.Tensor,
    b_echo: torch.Tensor,
    w_uctrl: torch.Tensor,
    b_uctrl: torch.Tensor,
    w_hpre: torch.Tensor,
    b_hpre: torch.Tensor,
    w_rproj: torch.Tensor,
    b_rproj: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor,
    b_hh: torch.Tensor,
    w_pcgen: torch.Tensor,
    b_pcgen: torch.Tensor,
    w_pcup: torch.Tensor,
    b_pcup: torch.Tensor,
    w_pcdown: torch.Tensor,
    b_pcdown: torch.Tensor,
    w_h1w: torch.Tensor,
    b_h1w: torch.Tensor,
    attractors: torch.Tensor,
    attr_scale: torch.Tensor,
    w_roin: torch.Tensor,
    b_roin: torch.Tensor,
    ro_ln_w: torch.Tensor,
    ro_ln_b: torch.Tensor,
    w_roout: torch.Tensor,
    b_roout: torch.Tensor,
    err_prec: torch.Tensor,
    surprise_scale: torch.Tensor,
    gamma1: torch.Tensor,
    gamma2: torch.Tensor,
    d: int,
    de: int,
    dk: int,
    dv: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Single C++-fused TorchScript step (exact causal match to forward_sequence!)."""
    z_t = F.layer_norm(F.embedding(token, emb_w), [d], enc_ln_w, enc_ln_b, 1e-5)
    s_all = F.linear(z_t, w_sens)
    k_t = s_all[:, :dk]
    e_in = s_all[:, dk : dk + de]
    val_z_t = s_all[:, dk + de : dk + de + dv]
    pred_z_cur = s_all[:, dk + de + dv :]

    u_t = F.linear(torch.cat([e_in, e_hist], dim=-1), w_echo, b_echo)
    u_ctrl_t = F.linear(u_t, w_uctrl, b_uctrl)
    k_lags4 = torch.cat([k_t.unsqueeze(1), k_hist], dim=1)
    c_norm = F.normalize(attractors, p=2.0, dim=-1, eps=1e-6)

    h1, M_new, r_t, pc_sq = _jit_step_recurrence(
        h,
        M,
        z_t,
        k_lags4,
        u_t,
        u_ctrl_t,
        val_z_t,
        pred_z_prev,
        w_hpre,
        b_hpre,
        w_rproj,
        b_rproj,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        w_pcgen,
        b_pcgen,
        w_pcup,
        b_pcup,
        w_pcdown,
        b_pcdown,
        w_h1w,
        b_h1w,
        c_norm,
        attr_scale,
        err_prec,
        surprise_scale,
        gamma1,
        d,
        dk,
        dv,
    )

    # PC Tick 2: shared-weight iterative belief refinement before readout
    gen2 = F.linear(h1, w_pcgen, b_pcgen)
    ab2 = F.linear(torch.cat([h1, u_t - gen2[:, :d], r_t - gen2[:, d:]], dim=-1), w_pcup, b_pcup)
    a2, b2 = ab2.chunk(2, dim=-1)
    h2 = h1 + gamma2 * F.linear(F.silu(a2) * b2, w_pcdown, b_pcdown)

    ro_h = F.silu(F.layer_norm(F.linear(torch.cat([h2, r_t], dim=-1), w_roin, b_roin), [d], ro_ln_w, ro_ln_b, 1e-5))
    logits = F.linear(ro_h, w_roout, b_roout)

    new_e_hist = torch.cat([e_in, e_hist[:, : 2 * de]], dim=-1)
    new_k_hist = k_lags4[:, :3]
    new_prev_toks = torch.cat([token.unsqueeze(1), prev_toks[:, :2]], dim=1)
    return logits, h1, h2, M_new, pred_z_cur, new_e_hist, new_k_hist, new_prev_toks, pc_sq


class ActivePredEngine(BaseArchitecture):
    name = "IslandD-ActivePredEngine (PC+Surprise-Delta+CLS)"
    paradigm = "Island D: Active Predictive-Coding & Surprise-Driven Episodic Consolidation"

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        self.vocab_size = cfg.vocab_size
        self.d = 64
        self.d_echo = 32
        self.d_pc = 72
        self.d_k = 24
        self.d_v = 24
        self.n_attractors = 24

        d = self.d
        dk = self.d_k
        dv = self.d_v

        # 1. Sensory Encoder + Fused Sensory Projections (k_t, e_t_in, val_z_t, pred_z)
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.enc_ln = nn.LayerNorm(d)
        self.sensory_proj = nn.Linear(d, dk + self.d_echo + dv + d, bias=False)

        # Compact 4-step sensory echo mixer + fused 3-port control logits ([read0, read1, write] x 5 + beta)
        self.echo_out = nn.Linear(4 * self.d_echo, d)
        self.u_ctrl = nn.Linear(d, 16)
        with torch.no_grad():
            init_b = torch.zeros(16)
            init_b[0] = 0.5       # read port 0 -> lag 0 (current token)
            init_b[5 + 1] = 0.5   # read port 1 -> lag 1 (previous token)
            init_b[10 + 1] = 0.4  # write addr  -> slight lag 1 preference
            init_b[15] = -0.5     # write gate  -> selective opening
            self.u_ctrl.bias.copy_(init_b)

        # 2. Fused Prior-State Projections: (pred_h [d], k_ctx [3*dk], ptr_h [15])
        self.h_pre_proj = nn.Linear(d, d + 3 * dk + 15)
        self.err_prec = nn.Parameter(torch.full((d,), 0.25))
        self.surprise_scale = nn.Parameter(torch.tensor(0.5))

        # 3. Dual-Port Memory Read Mixing
        self.r_proj = nn.Linear(2 * dv, d)

        # 4. Working Belief + 2-Step Local Predictive-Coding SwiGLU Refinement (Unmixed u & r!)
        self.gru = nn.GRUCell(d, d)
        self.pc_gen = nn.Linear(d, 2 * d)                # predicts (u_hat, r_hat)
        self.pc_up = nn.Linear(3 * d, 2 * self.d_pc)     # SwiGLU over [h, du, dr]
        self.pc_down = nn.Linear(self.d_pc, d)
        self.gamma1 = nn.Parameter(torch.full((d,), 0.35))
        self.gamma2 = nn.Parameter(torch.full((d,), 0.35))

        # 5. Post-Tick-1 Write Projection -> (beta_h [1], val_h [dv], copy_gate [1]) + Hopfield Attractors
        self.h1_write_proj = nn.Linear(d, 1 + dv + 1)
        self.attractors = nn.Parameter(torch.randn(self.n_attractors, dv) * 0.25)
        self.attr_scale = nn.Parameter(torch.tensor(0.25))

        # 6. Readout Head (Tick-2 refined PC belief + direct episodic memory highway)
        self.ro_in = nn.Linear(2 * d, d)
        self.ro_ln = nn.LayerNorm(d)
        self.ro_out = nn.Linear(d, cfg.vocab_size)

        # 7. Persistent Hippocampal Long-Term Episodic Consolidation Store (CLS Buffers)
        self.ltm_slots = 512
        self.d_vsa = 128
        self.d_ltm_key = self.d_vsa + d
        g = torch.Generator(device="cpu").manual_seed(cfg.seed + 9001)
        bipolar = torch.randint(0, 2, (cfg.vocab_size, self.d_vsa), generator=g, dtype=torch.float32) * 2.0 - 1.0
        self.register_buffer("vsa_table", bipolar)
        self.register_buffer("ltm_keys", torch.zeros(self.ltm_slots, self.d_ltm_key))
        self.register_buffer("ltm_vals", torch.zeros(self.ltm_slots, cfg.vocab_size))
        self.register_buffer("ltm_count", torch.zeros(1, dtype=torch.long))
        self.register_buffer("ltm_ptr", torch.zeros(1, dtype=torch.long))
        self._has_ltm = False

    def get_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=4e-3, weight_decay=1e-2)

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros(batch_size, self.d, device=device),
            torch.zeros(batch_size, self.d_k, self.d_v, device=device),
            torch.zeros(batch_size, self.d, device=device),
            torch.zeros(batch_size, 3 * self.d_echo, device=device),
            torch.zeros(batch_size, 3, self.d_k, device=device),
            torch.zeros(batch_size, 3, dtype=torch.long, device=device),
        )

    def _compute_vsa_key(
        self,
        tok_t: torch.Tensor,
        prev_toks: torch.Tensor,
        h_t: torch.Tensor,
    ) -> torch.Tensor:
        b0 = self.vsa_table[tok_t]
        b1 = torch.roll(self.vsa_table[prev_toks[:, 0]], shifts=1, dims=-1)
        b2 = torch.roll(self.vsa_table[prev_toks[:, 1]], shifts=2, dims=-1)
        b3 = torch.roll(self.vsa_table[prev_toks[:, 2]], shifts=3, dims=-1)
        vsa = (b0 * b1 * b2 * b3) * (self.d_vsa ** -0.5)
        h_norm = F.normalize(h_t, p=2, dim=-1, eps=1e-6)
        key = torch.cat([vsa * 0.9219544, h_norm * 0.3872983], dim=-1)
        return F.normalize(key, p=2, dim=-1, eps=1e-6)

    def _apply_ltm(
        self,
        slow_logits: torch.Tensor,
        tok_t: torch.Tensor,
        prev_toks: torch.Tensor,
        h_t: torch.Tensor,
    ) -> torch.Tensor:
        n_act = int(self.ltm_count.item())
        if n_act == 0:
            return slow_logits
        q_key = self._compute_vsa_key(tok_t, prev_toks, h_t)
        k_act = self.ltm_keys[:n_act]
        v_act = self.ltm_vals[:n_act]
        sims = torch.matmul(q_key, k_act.t())
        max_sim, _ = sims.max(dim=-1, keepdim=True)
        gate = torch.sigmoid(30.0 * (max_sim - 0.72))
        weights = F.softmax(25.0 * (sims - max_sim), dim=-1)
        ltm_logits = torch.matmul(weights, v_act)
        return (1.0 - gate) * slow_logits + gate * ltm_logits

    def _readout_slow(self, ro_feat: torch.Tensor) -> torch.Tensor:
        return self.ro_out(F.silu(self.ro_ln(self.ro_in(ro_feat))))

    def step(
        self,
        token: torch.Tensor,
        state: Optional[tuple[torch.Tensor, ...]],
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        h, M, pred_z_prev, e_hist, k_hist, prev_toks = state
        logits, h1, h2, M_new, pred_z_cur, new_e_hist, new_k_hist, new_prev_toks, pc_sq = _jit_full_step(
            token,
            h,
            M,
            pred_z_prev,
            e_hist,
            k_hist,
            prev_toks,
            self.tok_emb.weight,
            self.enc_ln.weight,
            self.enc_ln.bias,
            self.sensory_proj.weight,
            self.echo_out.weight,
            self.echo_out.bias,
            self.u_ctrl.weight,
            self.u_ctrl.bias,
            self.h_pre_proj.weight,
            self.h_pre_proj.bias,
            self.r_proj.weight,
            self.r_proj.bias,
            self.gru.weight_ih,
            self.gru.weight_hh,
            self.gru.bias_ih,
            self.gru.bias_hh,
            self.pc_gen.weight,
            self.pc_gen.bias,
            self.pc_up.weight,
            self.pc_up.bias,
            self.pc_down.weight,
            self.pc_down.bias,
            self.h1_write_proj.weight,
            self.h1_write_proj.bias,
            self.attractors,
            self.attr_scale,
            self.ro_in.weight,
            self.ro_in.bias,
            self.ro_ln.weight,
            self.ro_ln.bias,
            self.ro_out.weight,
            self.ro_out.bias,
            self.err_prec,
            self.surprise_scale,
            self.gamma1,
            self.gamma2,
            self.d,
            self.d_echo,
            self.d_k,
            self.d_v,
        )
        if self._has_ltm:
            logits = self._apply_ltm(logits, token, prev_toks, h2)
        new_state = (h1, M_new, pred_z_cur, new_e_hist, new_k_hist, new_prev_toks)
        info: dict[str, Any] = {"compute_steps": 2.0}
        if self.training:
            info["aux_loss"] = 0.08 * pc_sq
        return logits, new_state, info

    def _run_seq_internal(
        self,
        tokens: torch.Tensor,
        state: tuple[torch.Tensor, ...],
        compute_pc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
        B, L = tokens.shape
        h, M, pred_z_prev, e_hist, k_hist, prev_toks = state
        d = self.d
        dk = self.d_k
        de = self.d_echo
        dv = self.d_v

        z_seq = self.enc_ln(self.tok_emb(tokens))
        s_seq = self.sensory_proj(z_seq)
        k_seq = s_seq[:, :, :dk]
        e_seq = s_seq[:, :, dk : dk + de]
        val_z_seq = s_seq[:, :, dk + de : dk + de + dv]
        pred_z_seq = s_seq[:, :, dk + de + dv :]

        e_pad = torch.cat([torch.flip(e_hist.view(B, 3, de), dims=[1]), e_seq], dim=1)
        echo_cat = torch.cat(
            [e_pad[:, 3 : L + 3], e_pad[:, 2 : L + 2], e_pad[:, 1 : L + 1], e_pad[:, 0:L]],
            dim=-1,
        )
        u_seq = self.echo_out(echo_cat)
        u_ctrl_seq = self.u_ctrl(u_seq)

        k_pad = torch.cat([torch.flip(k_hist, dims=[1]), k_seq], dim=1)
        k_lags4_seq = torch.stack(
            [k_pad[:, 3 : L + 3], k_pad[:, 2 : L + 2], k_pad[:, 1 : L + 1], k_pad[:, 0:L]],
            dim=2,
        )
        pred_z_prev_seq = torch.cat([pred_z_prev.unsqueeze(1), pred_z_seq[:, :-1]], dim=1)

        c_norm = F.normalize(self.attractors, p=2, dim=-1, eps=1e-6)
        c_norm_t = c_norm.t()

        h1_list = []
        r_list = []
        pc_loss_accum = None

        for t in range(L):
            z_t = z_seq[:, t]
            u_t = u_seq[:, t]
            u_ctrl_t = u_ctrl_seq[:, t]
            k_lags4 = k_lags4_seq[:, t]

            h_pre = self.h_pre_proj(h)
            pred_h = h_pre[:, :d]
            k_ctx = h_pre[:, d : d + 3 * dk].view(B, 3, dk)
            ptr_h = h_pre[:, d + 3 * dk :]

            z_hat = pred_h + pred_z_prev_seq[:, t]
            err_t = z_t - z_hat
            if compute_pc and t > 0:
                pc_sq = (z_hat - z_t.detach()).pow(2).mean()
                pc_loss_accum = pc_sq if pc_loss_accum is None else pc_loss_accum + pc_sq
            s_t = (err_t * err_t).mean(dim=-1, keepdim=True)

            alpha_all = F.softmax((u_ctrl_t[:, :15] + ptr_h).view(B, 3, 5), dim=-1)
            Q_all = F.normalize(
                torch.bmm(alpha_all[:, :, :4], k_lags4) + alpha_all[:, :, 4:5] * k_ctx,
                p=2,
                dim=-1,
                eps=1e-6,
            )
            R_all = torch.bmm(Q_all, M)
            r_t = self.r_proj(R_all[:, :2].reshape(B, 2 * dv))
            k_w = Q_all[:, 2]
            v_old = R_all[:, 2]

            h0 = self.gru(u_t + r_t + self.err_prec * err_t, h)
            gen1 = self.pc_gen(h0)
            a1, b1 = self.pc_up(torch.cat([h0, u_t - gen1[:, :d], r_t - gen1[:, d:]], dim=-1)).chunk(2, dim=-1)
            h = h0 + self.gamma1 * self.pc_down(F.silu(a1) * b1)

            h1_w = self.h1_write_proj(h)
            beta = torch.sigmoid(u_ctrl_t[:, 15:16] + h1_w[:, :1] + self.surprise_scale * s_t)
            g_copy = torch.sigmoid(h1_w[:, 1 + dv : 2 + dv])
            v_raw = (1.0 - g_copy) * h1_w[:, 1 : 1 + dv] + g_copy * val_z_seq[:, t]
            v_unit = F.normalize(v_raw, p=2.0, dim=-1, eps=1e-6)
            v_snap = torch.matmul(F.softmax(4.0 * torch.matmul(v_unit, c_norm_t), dim=-1), c_norm)
            v_w = F.layer_norm(v_raw + self.attr_scale * v_snap, (dv,))
            M = M + torch.bmm((beta * k_w).unsqueeze(2), (v_w - v_old).unsqueeze(1))

            h1_list.append(h)
            r_list.append(r_t)

        h1_all = torch.stack(h1_list, dim=1)
        r_all = torch.stack(r_list, dim=1)

        # Vectorized PC Tick 2 across ALL timesteps in ONE batched AMX GEMM!
        gen2 = self.pc_gen(h1_all)
        a2, b2 = self.pc_up(
            torch.cat([h1_all, u_seq - gen2[:, :, :d], r_all - gen2[:, :, d:]], dim=-1)
        ).chunk(2, dim=-1)
        h2_all = h1_all + self.gamma2 * self.pc_down(F.silu(a2) * b2)

        ro_all = torch.cat([h2_all, r_all], dim=-1)
        tok_pad = torch.cat([torch.flip(prev_toks, dims=[1]), tokens], dim=1)
        new_e_hist = torch.flip(e_pad[:, L : L + 3], dims=[1]).reshape(B, 3 * de)
        new_k_hist = torch.flip(k_pad[:, L : L + 3], dims=[1])
        new_prev_toks = torch.flip(tok_pad[:, L : L + 3], dims=[1])
        new_state = (h, M, pred_z_seq[:, -1], new_e_hist, new_k_hist, new_prev_toks)
        pc_total = pc_loss_accum if pc_loss_accum is not None else torch.zeros((), device=tokens.device)
        return ro_all, h2_all, new_state, pc_total, tok_pad

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Optional[tuple[torch.Tensor, ...]] = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], dict[str, Any]]:
        B, L = tokens.shape
        device = tokens.device
        if state is None:
            state = self.init_state(B, device)

        ro_all, h2_all, new_state, pc_total, tok_pad = self._run_seq_internal(
            tokens, state, compute_pc=self.training
        )
        logits = self._readout_slow(ro_all)

        if self._has_ltm:
            pt_seq = torch.stack(
                [tok_pad[:, 2 : L + 2], tok_pad[:, 1 : L + 1], tok_pad[:, 0:L]],
                dim=2,
            )
            logits = self._apply_ltm(
                logits.reshape(B * L, self.vocab_size),
                tokens.reshape(B * L),
                pt_seq.reshape(B * L, 3),
                h2_all.reshape(B * L, self.d),
            ).reshape(B, L, self.vocab_size)

        info: dict[str, Any] = {"compute_steps": 2.0}
        if self.training and L > 1:
            info["aux_loss"] = 0.08 * (pc_total / max(L - 1, 1))
        return logits, new_state, info

    @torch.no_grad()
    def online_update(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        state: Any = None,
        lr: float = 1e-2,
        steps: int = 1,
    ) -> Any:
        """Surprise-driven hippocampal episodic consolidation (Complementary Learning Systems)."""
        was_training = self.training
        self.eval()

        B, L = tokens.shape
        device = tokens.device
        init_st = self.init_state(B, device)
        ro_all, h2_all, final_state, _, tok_pad = self._run_seq_internal(
            tokens, init_st, compute_pc=False
        )
        slow_logits = self._readout_slow(ro_all)
        pt_seq = torch.stack([tok_pad[:, 2 : L + 2], tok_pad[:, 1 : L + 1], tok_pad[:, 0:L]], dim=2)

        active_pos = (mask > 0.5).nonzero(as_tuple=False)
        if active_pos.numel() > 0:
            b_idx = active_pos[:, 0]
            t_idx = active_pos[:, 1]
            q_toks = tokens[b_idx, t_idx]
            q_prev = pt_seq[b_idx, t_idx]
            q_h = h2_all[b_idx, t_idx]
            q_tgt = targets[b_idx, t_idx]
            q_slow = slow_logits[b_idx, t_idx]

            cur_logits = self._apply_ltm(q_slow, q_toks, q_prev, q_h) if self._has_ltm else q_slow
            probs = F.softmax(cur_logits, dim=-1)
            tgt_prob = probs[torch.arange(q_tgt.size(0), device=device), q_tgt]
            surprise = 1.0 - tgt_prob

            keys = self._compute_vsa_key(q_toks, q_prev, q_h)
            target_vecs = F.one_hot(q_tgt, num_classes=self.vocab_size).float() * 10.0

            for i in range(keys.size(0)):
                if float(surprise[i].item()) < 0.05:
                    continue
                k_i = keys[i]
                v_i = target_vecs[i]
                n_act = int(self.ltm_count.item())
                if n_act > 0:
                    sims = torch.matmul(self.ltm_keys[:n_act], k_i)
                    best_sim, best_idx = sims.max(dim=0)
                    if float(best_sim.item()) > 0.94:
                        idx = int(best_idx.item())
                        self.ltm_keys[idx].copy_(k_i)
                        self.ltm_vals[idx].copy_(v_i)
                        continue

                slot = int(self.ltm_ptr.item()) % self.ltm_slots
                self.ltm_keys[slot].copy_(k_i)
                self.ltm_vals[slot].copy_(v_i)
                self.ltm_ptr.fill_((slot + 1) % self.ltm_slots)
                if n_act < self.ltm_slots:
                    self.ltm_count.fill_(n_act + 1)
                self._has_ltm = True

        self.train(was_training)
        return detach_state(final_state)


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return ActivePredEngine(cfg)
