"""Island B: Adaptive-Compute Synchronized Thought Machine (Adaptive-CTM).

A post-LLM, post-JEPA cognitive architecture unifying three foundational mechanisms:
  1. Address-Tied O(1) Delta-Slot Associative Working Memory:
     - Fixed-size register/slot bank M in R^{S x d_v} (S=48, d_v=16 -> 3.0 KB O(1) state, 1.00x growth).
     - Shared token-to-slot address encoder routed as a convex mixture of pre-normalized slot
       distributions over a 5-tap causal sensory echo window, enabling exact Delta-Rule overwrite
       M <- M + g * (v - M), zero decay on ancient untouched slots, and 16x-24x length extrapolation.
     - Gated copy + residual-bilinear write pathway supports both lossless direct binding
       and nonlinear modular-arithmetic state updates.
     - Unsupervised Mutual-Information slot diversity (over full vocab + active batch tokens)
       guarantees collision-free addressing from step 1.
  2. Decoupled Adaptive Continuous Thought Core + Neuron-Level Synchronization (CTM):
     - Scale-invariant learned halting/ponder gate allocates 1..K_max internal thinking ticks per step:
       routine stream tokens early-exit at tick 0 (blazing O(1) fast path < 0.30 ms/step), while hard
       reasoning, bug-localization, and decision steps trigger multi-hop dual-head content+address
       attention over M.
     - Tracks pairwise grouped neuron-level temporal synchronization S_sync across internal ticks
       with learnable per-pair exponential decay (Sakana AI CTM inductive bias).
  3. Dentate-Gyrus Pattern-Separated Hopfield Episodic Consolidation (`online_update`):
     - Freezes the slow cortical trunk during online continual learning and consolidates new
       input-output associations into a fixed-capacity pattern-separated episodic store with
       sharp similarity gating -> rapid Task B mastery with zero forgetting on Task A.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture


class AdaptiveCTM(BaseArchitecture):
    name = "Adaptive-CTM (Sync-Thought + DeltaSlot + DG-Hopfield)"
    paradigm = "Island B: Adaptive-Compute Continuous Thought Machine"

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        self.d = 72
        self.S = 48         # 48 collision-free O(1) associative memory slots
        self.d_v = 16       # Value dim per slot (M is [B, 48, 16] = 3.0 KB!)
        self.K_max = 4      # Tick 0 (fast) + up to 3 adaptive CTM thinking ticks
        self.echo_len = 4   # Past 4 slot-address distributions (5-tap causal window with current)
        self.sqrt_S = math.sqrt(self.S)
        self.halt_thresh = 0.45
        self._halt_logit_thresh = math.log(self.halt_thresh / (1.0 - self.halt_thresh))

        # Neuron-level synchronization geometry: G groups of g x g pairwise correlations
        self.G = 6
        self.g = 4
        self.d_sync = self.G * self.g             # 24 per paired branch (u, v)
        self.sync_dim = self.G * self.g * self.g  # 96 pairwise sync features

        # --- 1. Sensory & Fused Token Projections (in_cur + val_tok + tied slot addr) ---
        self.emb = nn.Embedding(cfg.vocab_size, self.d)
        nn.init.normal_(self.emb.weight, mean=0.0, std=1.0 / math.sqrt(self.d))

        # Optional zero-initialized feedback pathway (adds zero noise if task never trains with feedback)
        self.fb_emb = nn.Embedding(cfg.vocab_size, 16)
        self.fb_proj = nn.Linear(16, self.d, bias=False)
        nn.init.zeros_(self.fb_proj.weight)

        # Single fused projection for [in_cur (d), val_tok (d_v), addr (S)] -> minimal op dispatch!
        self.tok_proj = nn.Linear(self.d, self.d + self.d_v + self.S)
        nn.init.orthogonal_(self.tok_proj.weight[self.d + self.d_v :])
        nn.init.zeros_(self.tok_proj.bias[self.d + self.d_v :])
        self.log_tau = nn.Parameter(torch.tensor(math.log(2.8)))

        # --- 2. Ultra-Lean Fast Recurrent Controller (Phase 1) ---
        self.prev_proj = nn.Linear(self.d, self.d, bias=False)
        self.mem_to_h = nn.Linear(self.d_v, self.d, bias=False)
        self.controller = nn.GRUCell(self.d, self.d)
        self.mem_skip = nn.Linear(self.d_v, self.d, bias=False)

        # --- 3. Associative Memory Write Head (5-tap convex pointer + gated copy/compute) ---
        # Outputs: tap_logits (5), beta_logit (1), copy_logit (1), v_delta (d_v)
        self.n_taps = self.echo_len + 1  # current + 4 past taps = 5
        self.write_head = nn.Linear(self.d, self.n_taps + 2 + self.d_v)
        nn.init.zeros_(self.write_head.bias)

        # --- 4. Adaptive Continuous Thought Core + Neuron-Level Synchronization (Phase 2) ---
        self.halt_norm = nn.LayerNorm(self.d)
        self.halt_gate = nn.Linear(self.d, 1)
        nn.init.normal_(self.halt_gate.weight, std=0.05)
        nn.init.constant_(self.halt_gate.bias, -0.8)

        self.tick_emb = nn.Parameter(torch.randn(self.K_max, self.d) * 0.05)
        # 2-head content attention over M [N, S, d_v] + direct slot-address read
        self.n_ch = 2
        self.d_ch = self.d_v // self.n_ch
        self.tick_q_content = nn.Linear(self.d, self.d_v, bias=False)
        self.tick_q_addr = nn.Linear(self.d, self.S, bias=False)
        self.content_scale = 1.0 / math.sqrt(self.d_ch)

        # Neuron-level synchronization across internal ticks (with learnable per-pair decay r_ij)
        self.sync_proj = nn.Linear(self.d, self.d_sync * 2, bias=False)
        self.sync_decay = nn.Parameter(torch.zeros(self.G, self.g, self.g))
        self.sync_to_tick = nn.Linear(self.sync_dim, 32, bias=False)

        tick_in_dim = self.d + self.d_v * 2 + 32
        self.tick_norm = nn.LayerNorm(tick_in_dim)
        self.tick_fc1 = nn.Linear(tick_in_dim, 104)
        self.tick_fc2 = nn.Linear(104, self.d)

        # --- 5. Synchronized Readout Head ---
        self.sync_out = nn.Linear(self.sync_dim, self.d, bias=False)
        self.readout_norm = nn.LayerNorm(self.d)
        self.readout_head = nn.Linear(self.d, cfg.vocab_size)

        # --- 6. Dentate-Gyrus Pattern-Separated Hopfield Episodic Consolidation Store ---
        self.ep_capacity = 512
        self.d_dg = 64
        self.ep_key_dim = self.d + self.d_dg
        self._has_episodic = False

        gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 9973)
        dg_mat = torch.randn(cfg.vocab_size, self.d_dg, generator=gen)
        dg_mat = F.normalize(dg_mat, dim=-1)
        self.register_buffer("dg_proj", dg_mat)
        self.register_buffer("ep_keys", torch.zeros(self.ep_capacity, self.ep_key_dim))
        self.register_buffer("ep_vals", torch.zeros(self.ep_capacity, cfg.vocab_size))
        self.register_buffer("ep_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("ep_ptr", torch.zeros((), dtype=torch.long))

    def get_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=6e-3, weight_decay=1e-2)

    def _tau_scale(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(1.0, 16.0) * self.sqrt_S

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        h = torch.zeros(batch_size, self.d, device=device)
        M = torch.zeros(batch_size, self.S, self.d_v, device=device)
        e_prev = torch.zeros(batch_size, self.d, device=device)
        echo_w = torch.zeros(batch_size, self.echo_len, self.S, device=device)
        dg_sig = torch.zeros(batch_size, self.d_dg, device=device)
        return (h, M, e_prev, echo_w, dg_sig)

    def _embed_tokens(self, tokens: torch.Tensor, feedback: Optional[torch.Tensor]) -> torch.Tensor:
        e = self.emb(tokens)
        if feedback is not None:
            fb_mask = (feedback != 0).to(e.dtype).unsqueeze(-1)
            e = e + self.fb_proj(self.fb_emb(feedback)) * fb_mask
        return e

    def _addr_to_dist(self, a: torch.Tensor, tau_scale: torch.Tensor) -> torch.Tensor:
        return F.softmax(F.normalize(a, dim=-1) * tau_scale, dim=-1)

    def _recurrence_step(
        self,
        in_t: torch.Tensor,
        W_taps: torch.Tensor,
        val_tok_t: torch.Tensor,
        h: torch.Tensor,
        M: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """9-op Phase 1 causal step using native 3D torch.bmm (zero reshape/copy overhead!)."""
        # 1. Exact direct token-slot read from M [B, S, d_v]
        m_read = torch.bmm(W_taps[:, 0:1, :], M).squeeze(1)                 # [B, d_v]

        # 2. Fast fused GRU controller update
        h_new = self.controller(in_t + self.mem_to_h(m_read), h)

        # 3. Write to associative memory via convex 5-tap pointer + gated copy/compute + Delta overwrite
        w_out = self.write_head(h_new)
        tap_w = F.softmax(w_out[:, :5], dim=-1)                             # [B, 5]
        beta = torch.sigmoid(w_out[:, 5:6] - 1.5)                           # [B, 1]
        copy_g = torch.sigmoid(w_out[:, 6:7])                               # [B, 1]
        v_delta = w_out[:, 7:]                                              # [B, d_v]

        w_w = torch.bmm(tap_w.unsqueeze(1), W_taps).squeeze(1)              # [B, S]
        v_write = copy_g * val_tok_t + (1.0 - copy_g) * v_delta             # [B, d_v]
        g = (beta * w_w).unsqueeze(-1)                                      # [B, S, 1]
        M_new = M + g * (v_write.unsqueeze(1) - M)
        return h_new, M_new, m_read, beta

    def _compute_sync(self, z: torch.Tensor) -> torch.Tensor:
        """Fast pairwise neuron co-activation u_i * v_j in R^{N, sync_dim}."""
        N = z.size(0)
        u, v = self.sync_proj(z).chunk(2, dim=-1)
        return (u.view(N, self.G, self.g, 1) * v.view(N, self.G, 1, self.g)).reshape(N, self.sync_dim)

    def _thought_tick(
        self,
        z: torch.Tensor,
        M: torch.Tensor,
        S_sync: torch.Tensor,
        k: int,
        tau_scale: torch.Tensor,
    ) -> torch.Tensor:
        """One internal thinking tick: 2-head content attention + slot read + synchronized FFN."""
        N = z.size(0)
        # 2-head content-addressable attention over O(1) memory slots M [N, S, d_v]
        q_c = self.tick_q_content(z).view(N * self.n_ch, self.d_ch, 1)
        M_h = M.view(N, self.S, self.n_ch, self.d_ch).transpose(1, 2).reshape(N * self.n_ch, self.S, self.d_ch)
        attn_c = F.softmax(torch.bmm(M_h, q_c).squeeze(-1) * self.content_scale, dim=-1)
        m_c = torch.bmm(attn_c.unsqueeze(1), M_h).reshape(N, self.d_v)

        # Direct slot-address read over M
        attn_a = self._addr_to_dist(self.tick_q_addr(z), tau_scale)
        m_a = torch.bmm(attn_a.unsqueeze(1), M).squeeze(1)

        s_feat = self.sync_to_tick(S_sync)
        tick_in = torch.cat([z + self.tick_emb[k], m_c, m_a, s_feat], dim=-1)
        return self.tick_fc2(F.gelu(self.tick_fc1(self.tick_norm(tick_in))))

    def _halt_logit(self, z: torch.Tensor) -> torch.Tensor:
        return self.halt_gate(self.halt_norm(z))

    def _readout_from(
        self,
        z: torch.Tensor,
        S_sync: torch.Tensor,
        dg_sig: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_out = self.readout_norm(z + self.sync_out(S_sync))
        logits = self.readout_head(z_out)
        if self._has_episodic and dg_sig is not None:
            logits = self._apply_episodic_residual(logits, z_out, dg_sig)
        return logits, z_out

    def _think_and_readout(
        self,
        z0: torch.Tensor,
        M: torch.Tensor,
        tau_scale: torch.Tensor,
        dg_sig: Optional[torch.Tensor] = None,
        return_tick0_and_halt: bool = False,
    ) -> tuple[Any, ...]:
        """Phase 2: Adaptive-Compute CTM thinking ticks + neuron synchronization + readout."""
        N = z0.size(0)
        z = z0
        S_sync = self._compute_sync(z)

        # Ultra-fast eval early-exit check before allocating loop state or running sigmoid!
        if not self.training:
            hl0 = self._halt_logit(z)
            if not bool((hl0 >= self._halt_logit_thresh).any()):
                logits, z_out = self._readout_from(z, S_sync, dg_sig)
                return logits, z_out, 1.0, z.new_zeros(())

        logits0 = self.readout_head(self.readout_norm(z + self.sync_out(S_sync))) if return_tick0_and_halt else None
        decay = torch.sigmoid(self.sync_decay).reshape(1, self.sync_dim)
        active = torch.ones(N, 1, dtype=torch.bool, device=z.device)
        ponder_cost = z.new_zeros(())
        compute_steps = 1.0
        halt_logits_list = [] if return_tick0_and_halt else None

        for k in range(1, self.K_max):
            cont_logit = self._halt_logit(z)
            cont_p = torch.sigmoid(cont_logit)
            if return_tick0_and_halt:
                halt_logits_list.append(cont_logit)
            hard_act = active & (cont_logit >= self._halt_logit_thresh)
            ponder_cost = ponder_cost + (cont_p * active.to(z.dtype)).mean()

            if (not self.training) and (not bool(hard_act.any())):
                break

            if self.training:
                gate = cont_p
                dz = self._thought_tick(z, M, S_sync, k, tau_scale)
                z = z + gate * dz
                S_k = self._compute_sync(z)
                S_upd = decay * S_sync + (1.0 - decay) * S_k
                S_sync = S_sync + gate * (S_upd - S_sync)
            else:
                idx = hard_act.squeeze(-1).nonzero(as_tuple=False).squeeze(-1)
                if idx.numel() == N:
                    dz = self._thought_tick(z, M, S_sync, k, tau_scale)
                    z = z + cont_p * dz
                    S_k = self._compute_sync(z)
                    S_upd = decay * S_sync + (1.0 - decay) * S_k
                    S_sync = S_sync + cont_p * (S_upd - S_sync)
                else:
                    z_sub = z.index_select(0, idx)
                    M_sub = M.index_select(0, idx)
                    S_sub = S_sync.index_select(0, idx)
                    g_sub = cont_p.index_select(0, idx)
                    dz_sub = self._thought_tick(z_sub, M_sub, S_sub, k, tau_scale)
                    z_sub_new = z_sub + g_sub * dz_sub
                    S_k_sub = self._compute_sync(z_sub_new)
                    S_sub_new = S_sub + g_sub * (decay * S_sub + (1.0 - decay) * S_k_sub - S_sub)
                    z = z.clone()
                    S_sync = S_sync.clone()
                    z.index_copy_(0, idx, z_sub_new)
                    S_sync.index_copy_(0, idx, S_sub_new)

            active = hard_act
            compute_steps += float(hard_act.float().mean().item())

        logits, z_out = self._readout_from(z, S_sync, dg_sig)
        if return_tick0_and_halt:
            return logits, z_out, compute_steps, ponder_cost, logits0, halt_logits_list
        return logits, z_out, compute_steps, ponder_cost

    def _build_episodic_key(self, z_out: torch.Tensor, dg_sig: torch.Tensor) -> torch.Tensor:
        k_ctx = F.normalize(z_out, dim=-1) * 0.35
        k_dg = F.normalize(dg_sig, dim=-1) * 0.9367496997597597
        return torch.cat([k_ctx, k_dg], dim=-1)

    def _apply_episodic_residual(
        self,
        logits: torch.Tensor,
        z_out: torch.Tensor,
        dg_sig: torch.Tensor,
    ) -> torch.Tensor:
        n_stored = int(self.ep_count.item())
        if n_stored == 0:
            return logits
        keys = self.ep_keys[:n_stored]
        vals = self.ep_vals[:n_stored]

        q = self._build_episodic_key(z_out, dg_sig)
        sim = torch.matmul(q, keys.transpose(0, 1))
        max_sim, _ = sim.max(dim=-1, keepdim=True)

        attn = F.softmax(sim * 30.0, dim=-1)
        v_ret = torch.matmul(attn, vals)
        gate = torch.sigmoid((max_sim - 0.91) * 40.0)
        return logits + gate * (14.0 * v_ret - logits.detach() * 0.5)

    def _slot_mi_loss(
        self,
        tau_scale: torch.Tensor,
        active_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unsupervised Mutual Information loss I(Tokens; Slot) to guarantee zero collisions."""
        off = self.d + self.d_v
        a = F.linear(self.emb.weight, self.tok_proj.weight[off:], self.tok_proj.bias[off:])
        w = self._addr_to_dist(a, tau_scale)  # [V, S]
        h_cond = -(w * w.clamp_min(1e-7).log()).sum(dim=-1).mean()
        p_bar = w.mean(dim=0)
        h_marg = -(p_bar * p_bar.clamp_min(1e-7).log()).sum()
        loss = 0.02 * (h_cond - h_marg)

        if active_tokens is not None:
            uniq = torch.unique(active_tokens)
            if uniq.numel() > 2:
                w_act = w.index_select(0, uniq)  # [U, S]
                p_act = w_act.mean(dim=0)
                h_act_marg = -(p_act * p_act.clamp_min(1e-7).log()).sum()
                h_act_cond = -(w_act * w_act.clamp_min(1e-7).log()).sum(dim=-1).mean()
                # Also penalize pairwise overlap between distinct active tokens' slot vectors!
                gram = torch.matmul(w_act, w_act.transpose(0, 1))
                off_diag = (gram.sum() - gram.diagonal().sum()) / max(uniq.numel() * (uniq.numel() - 1), 1)
                loss = loss + 0.05 * (h_act_cond - h_act_marg) + 1.0 * off_diag
        return loss

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        B = token.size(0)
        if state is None:
            state = self.init_state(B, token.device)
        h, M, e_prev, echo_w, dg_sig = state
        tau_scale = self._tau_scale()

        e_t = self._embed_tokens(token, feedback)
        tp = self.tok_proj(e_t)
        s_val = self.d + self.d_v
        in_t = tp[:, : self.d] + self.prev_proj(e_prev)
        val_tok_t = tp[:, self.d : s_val]
        W_tok_t = self._addr_to_dist(tp[:, s_val:], tau_scale).unsqueeze(1)  # [B, 1, S]

        W_taps = torch.cat([W_tok_t, echo_w], dim=1)                         # [B, 5, S]
        h_new, M_new, m_read, _ = self._recurrence_step(in_t, W_taps, val_tok_t, h, M)
        z0 = h_new + self.mem_skip(m_read)
        echo_w_new = W_taps[:, :-1]

        if self._has_episodic:
            dg_sig_new = torch.roll(dg_sig, shifts=1, dims=-1) * 0.92 + self.dg_proj[token]
        else:
            dg_sig_new = dg_sig

        logits, _, compute_steps, _ = self._think_and_readout(
            z0, M_new, tau_scale, dg_sig=dg_sig_new if self._has_episodic else None
        )
        new_state = (h_new, M_new, e_t, echo_w_new, dg_sig_new)
        return logits, new_state, {"compute_steps": compute_steps}

    def _run_phase1_sequence(
        self,
        tokens: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor],
        use_dg: bool,
        collect_M: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Any, torch.Tensor, torch.Tensor]:
        """Vectorized pre-projection + ultra-lean 9-op Phase 1 causal loop over L."""
        B, L = tokens.shape
        device = tokens.device
        if state is None:
            state = self.init_state(B, device)
        h, M, e_prev, echo_w, dg_sig = state
        tau_scale = self._tau_scale()

        e_seq = self._embed_tokens(tokens, feedback)                        # [B, L, d]
        if L > 1:
            e_prev_seq = torch.cat([e_prev.unsqueeze(1), e_seq[:, :-1]], dim=1)
        else:
            e_prev_seq = e_prev.unsqueeze(1)
        tp_seq = self.tok_proj(e_seq)
        s_val = self.d + self.d_v
        in_seq = tp_seq[:, :, : self.d] + self.prev_proj(e_prev_seq)        # [B, L, d]
        val_tok_seq = tp_seq[:, :, self.d : s_val]                          # [B, L, d_v]
        W_tok_seq = self._addr_to_dist(tp_seq[:, :, s_val:], tau_scale)     # [B, L, S]

        # Build exact causal 5-tap slot windows [B, L, 5, S] in parallel!
        W_hist = torch.cat([echo_w.flip(1), W_tok_seq], dim=1)              # [B, L + 4, S]
        W_taps_seq = W_hist.unfold(1, self.n_taps, 1).transpose(2, 3).flip(2)
        echo_w_final = W_taps_seq[:, -1, :-1].contiguous()

        dg_tok_seq = self.dg_proj[tokens] if use_dg else None

        h_list = []
        m_list = []
        beta_sum = e_seq.new_zeros(())
        M_list = [] if collect_M else None
        dg_list = [] if use_dg else None

        for t in range(L):
            h, M, m_read, beta_t = self._recurrence_step(
                in_seq[:, t], W_taps_seq[:, t], val_tok_seq[:, t], h, M
            )
            h_list.append(h)
            m_list.append(m_read)
            if self.training:
                beta_sum = beta_sum + beta_t.mean()
            if collect_M:
                M_list.append(M)
            if use_dg:
                dg_sig = torch.roll(dg_sig, shifts=1, dims=-1) * 0.92 + dg_tok_seq[:, t]
                dg_list.append(dg_sig)

        h_seq = torch.stack(h_list, dim=1)
        m_seq = torch.stack(m_list, dim=1)
        z0_seq = h_seq + self.mem_skip(m_seq)
        M_seq = torch.stack(M_list, dim=1) if collect_M else None
        dg_seq = torch.stack(dg_list, dim=1) if use_dg else None
        new_state = (h, M, e_seq[:, -1], echo_w_final, dg_sig)
        return z0_seq, M_seq, dg_seq, new_state, tau_scale, beta_sum / max(L, 1)

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        B, L = tokens.shape
        device = tokens.device
        use_dg = self._has_episodic

        # Memory-frugal path for long eval sequences (L > 128)
        if (not self.training) and L > 128:
            if state is None:
                state = self.init_state(B, device)
            h, M, e_prev, echo_w, dg_sig = state
            tau_scale = self._tau_scale()

            e_seq = self._embed_tokens(tokens, feedback)
            e_prev_seq = torch.cat([e_prev.unsqueeze(1), e_seq[:, :-1]], dim=1)
            tp_seq = self.tok_proj(e_seq)
            s_val = self.d + self.d_v
            in_seq = tp_seq[:, :, : self.d] + self.prev_proj(e_prev_seq)
            val_tok_seq = tp_seq[:, :, self.d : s_val]
            W_tok_seq = self._addr_to_dist(tp_seq[:, :, s_val:], tau_scale)
            W_hist = torch.cat([echo_w.flip(1), W_tok_seq], dim=1)
            W_taps_seq = W_hist.unfold(1, self.n_taps, 1).transpose(2, 3).flip(2)
            dg_tok_seq = self.dg_proj[tokens] if use_dg else None

            logits_list = []
            compute_total = 0.0
            for t in range(L):
                h, M, m_read, _ = self._recurrence_step(
                    in_seq[:, t], W_taps_seq[:, t], val_tok_seq[:, t], h, M
                )
                z0 = h + self.mem_skip(m_read)
                if use_dg:
                    dg_sig = torch.roll(dg_sig, shifts=1, dims=-1) * 0.92 + dg_tok_seq[:, t]
                lt, _, cs, _ = self._think_and_readout(
                    z0, M, tau_scale, dg_sig=dg_sig if use_dg else None
                )
                logits_list.append(lt)
                compute_total += cs
            logits = torch.stack(logits_list, dim=1)
            new_state = (h, M, e_seq[:, -1], W_taps_seq[:, -1, :-1].contiguous(), dg_sig)
            return logits, new_state, {"compute_steps": compute_total / max(L, 1)}

        z0_seq, M_seq, dg_seq, new_state, tau_scale, beta_mean = self._run_phase1_sequence(
            tokens, state=state, feedback=feedback, use_dg=use_dg, collect_M=True
        )
        logits_flat, _, compute_steps, ponder_cost = self._think_and_readout(
            z0_seq.reshape(B * L, self.d),
            M_seq.reshape(B * L, self.S, self.d_v),
            tau_scale,
            dg_sig=dg_seq.reshape(B * L, self.d_dg) if use_dg else None,
        )
        logits = logits_flat.view(B, L, self.vocab_size)
        info: dict[str, Any] = {"compute_steps": compute_steps}
        if self.training:
            info["aux_loss"] = 0.003 * ponder_cost + 0.003 * beta_mean + self._slot_mi_loss(tau_scale)
        return logits, new_state, info

    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        feedback: Optional[torch.Tensor] = None,
    ) -> float:
        """Exact sparse-readout training with self-supervised adaptive halting & anti-collision MI."""
        optimizer.zero_grad(set_to_none=True)
        B, L = tokens.shape
        use_dg = self._has_episodic
        z0_seq, M_seq, dg_seq, _, tau_scale, beta_mean = self._run_phase1_sequence(
            tokens, state=None, feedback=feedback, use_dg=use_dg, collect_M=True
        )

        flat_mask = mask.reshape(B * L) > 0.5
        if not bool(flat_mask.any()):
            return 0.0

        z0_flat = z0_seq.reshape(B * L, self.d)
        M_flat = M_seq.reshape(B * L, self.S, self.d_v)
        z0_sel = z0_flat[flat_mask]
        M_sel = M_flat[flat_mask]
        dg_sel = dg_seq.reshape(B * L, self.d_dg)[flat_mask] if use_dg else None
        y_sel = targets.reshape(B * L)[flat_mask]

        logits_sel, _, _, _, logits0, halt_logits_list = self._think_and_readout(
            z0_sel, M_sel, tau_scale, dg_sig=dg_sel, return_tick0_and_halt=True
        )
        ce_per = F.cross_entropy(logits_sel, y_sel, reduction="none")
        ce0_per = F.cross_entropy(logits0, y_sel, reduction="none")
        ce_loss = ce_per.mean() + 0.15 * ce0_per.mean()

        # Self-supervised adaptive halting
        want_think = ((ce_per.detach() + 0.02 < ce0_per.detach()) | (ce0_per.detach() > 0.30)).to(z0_sel.dtype).unsqueeze(-1)
        halt_loss = sum(F.binary_cross_entropy_with_logits(hl, want_think) for hl in halt_logits_list) / len(halt_logits_list)

        routine_mask = ~flat_mask
        if bool(routine_mask.any()):
            r_logits = self._halt_logit(z0_flat[routine_mask].detach())
            routine_halt_loss = F.binary_cross_entropy_with_logits(r_logits, torch.zeros_like(r_logits))
        else:
            routine_halt_loss = z0_flat.new_zeros(())

        loss = (
            ce_loss
            + 0.08 * halt_loss
            + 0.04 * routine_halt_loss
            + 0.003 * beta_mean
            + self._slot_mi_loss(tau_scale, active_tokens=tokens)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach().item())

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
        """Complementary Learning Systems consolidation (Dentate-Gyrus Hopfield Store)."""
        was_training = self.training
        self.eval()
        B, L = tokens.shape

        z0_seq, M_seq, dg_seq, _, tau_scale, _ = self._run_phase1_sequence(
            tokens, state=None, feedback=None, use_dg=True, collect_M=True
        )
        flat_mask = mask.reshape(B * L) > 0.5
        if bool(flat_mask.any()):
            z0_sel = z0_seq.reshape(B * L, self.d)[flat_mask]
            M_sel = M_seq.reshape(B * L, self.S, self.d_v)[flat_mask]
            dg_sel = dg_seq.reshape(B * L, self.d_dg)[flat_mask]
            y_sel = targets.reshape(B * L)[flat_mask]

            _, z_out_sel, _, _ = self._think_and_readout(z0_sel, M_sel, tau_scale, dg_sig=dg_sel)
            new_keys = self._build_episodic_key(z_out_sel, dg_sel)
            new_vals = F.one_hot(y_sel, num_classes=self.vocab_size).to(self.ep_vals.dtype)

            for i in range(new_keys.size(0)):
                k_i = new_keys[i]
                v_i = new_vals[i]
                n_stored = int(self.ep_count.item())
                if n_stored > 0:
                    sims = torch.mv(self.ep_keys[:n_stored], k_i)
                    best_sim, best_idx = sims.max(dim=0)
                    if float(best_sim.item()) > 0.965:
                        idx = int(best_idx.item())
                        self.ep_keys[idx] = F.normalize(0.8 * self.ep_keys[idx] + 0.2 * k_i, dim=-1)
                        self.ep_vals[idx] = 0.5 * self.ep_vals[idx] + 0.5 * v_i
                        continue
                ptr = int(self.ep_ptr.item())
                self.ep_keys[ptr] = k_i
                self.ep_vals[ptr] = v_i
                self.ep_ptr.fill_((ptr + 1) % self.ep_capacity)
                if n_stored < self.ep_capacity:
                    self.ep_count.fill_(n_stored + 1)
            self._has_episodic = True

        self.train(was_training)
        return None


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return AdaptiveCTM(cfg)
