"""Pillar 2: Interactive Computer-Use World Simulator (MicroOSEnv).

A deterministic, blazing-fast simulated OS / Terminal + Structured GUI world:
  - 4 services (App, Auth, Db, WebUI) with hidden root-cause faults
  - Partial observability (agent sees only current view + last command output)
  - Multi-step diagnosis, repair, dependency ordering, restart, test verification, & UI submission
  - Evaluated via LIVE INTERACTIVE ROLLOUTS (no teacher forcing!) on both
    in-distribution workflows AND harder OOD compound-dependency workflows.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

import torch

from bench.protocol import BaseArchitecture
from bench.vocab import (
    BOS,
    ERR_TOK,
    OK_TOK,
    PAD,
    QUERY,
    key_tok,
    op_tok,
    sym_tok,
    val_tok,
)

# Actions (mapped to OP tokens 8..23 so they live cleanly inside shared vocab)
ACT_BASE = 8
ACT_CHECK_SVCS = 0
ACT_SELECT_0 = 1
ACT_SELECT_1 = 2
ACT_SELECT_2 = 3
ACT_SELECT_3 = 4
ACT_OPEN_LOGS = 5
ACT_FIX_PORT = 6
ACT_FIX_CONFIG = 7
ACT_CHMOD = 8
ACT_FIX_SYNTAX = 9
ACT_CLEAR_CACHE = 10
ACT_RESTART_SVC = 11
ACT_RUN_TESTS = 12
ACT_OPEN_BROWSER = 13
ACT_SUBMIT_UI = 14
ACT_DONE = 15
NUM_ACTIONS = 16

# Fault codes
FAULT_NONE = 0
FAULT_PORT = 1
FAULT_CONFIG = 2
FAULT_PERM = 3
FAULT_SYNTAX = 4
FAULT_CACHE = 5

FAULT_TO_FIX = {
    FAULT_PORT: ACT_FIX_PORT,
    FAULT_CONFIG: ACT_FIX_CONFIG,
    FAULT_PERM: ACT_CHMOD,
    FAULT_SYNTAX: ACT_FIX_SYNTAX,
    FAULT_CACHE: ACT_CLEAR_CACHE,
}

# Views
VIEW_TERMINAL = 0
VIEW_SERVICES = 1
VIEW_LOGS = 2
VIEW_TESTS = 3
VIEW_BROWSER = 4

# Component indices: 0=Db, 1=Auth, 2=App (depends on Db & Auth), 3=WebUI (depends on App)
NUM_COMPS = 4
COMP_DEPS = {
    0: [],
    1: [],
    2: [0, 1],
    3: [2],
}


@dataclass
class MicroOSState:
    faults: list[int]          # hidden fault per component (0 = fixed)
    restarted: list[bool]      # whether service is running cleanly after fix
    view: int = VIEW_TERMINAL
    selected: int = 0
    tests_passed: bool = False
    ui_submitted: bool = False
    done: bool = False
    steps: int = 0
    last_action: int = ACT_CHECK_SVCS
    last_ok: bool = True
    detail_code: int = 0       # visible diagnostic hint produced by last action


class MicroOSEnv:
    """Headless deterministic computer-use simulator."""

    def __init__(self, faults: list[int], max_steps: int = 24):
        self.init_faults = list(faults)
        self.max_steps = max_steps
        self.state = self._make_initial()

    def _make_initial(self) -> MicroOSState:
        restarted = [f == FAULT_NONE for f in self.init_faults]
        return MicroOSState(faults=list(self.init_faults), restarted=restarted)

    def reset(self) -> list[int]:
        self.state = self._make_initial()
        return self.observe()

    def _is_healthy(self, c: int) -> bool:
        return self.state.faults[c] == FAULT_NONE and self.state.restarted[c]

    def _deps_healthy(self, c: int) -> bool:
        return all(self._is_healthy(d) for d in COMP_DEPS[c])

    def observe(self) -> list[int]:
        """Compact 6-token partial observation frame."""
        s = self.state
        # Visible status summary of currently selected component (or global overview in SERVICES view)
        if s.view == VIEW_SERVICES:
            # Show first unhealthy component index as detail_code (or 4 if all healthy)
            first_bad = next((i for i in range(NUM_COMPS) if not self._is_healthy(i)), NUM_COMPS)
            status_sym = val_tok(first_bad)
        elif s.view == VIEW_LOGS:
            # Logs reveal the EXACT root fault of selected component!
            status_sym = val_tok(10 + s.faults[s.selected])
        elif s.view == VIEW_TESTS:
            status_sym = OK_TOK if s.tests_passed else ERR_TOK
        elif s.view == VIEW_BROWSER:
            status_sym = OK_TOK if s.ui_submitted else val_tok(20 + int(s.tests_passed))
        else:
            status_sym = sym_tok(s.detail_code % 20)

        return [
            sym_tok(s.view),
            key_tok(s.selected),
            status_sym,
            val_tok(s.detail_code % 30),
            op_tok(ACT_BASE + s.last_action),
            OK_TOK if s.last_ok else ERR_TOK,
        ]

    def step(self, action: int) -> tuple[list[int], bool, bool]:
        """Execute one computer-use action. Returns (obs_tokens, terminated, solved)."""
        s = self.state
        s.steps += 1
        s.last_action = action
        s.last_ok = True
        s.detail_code = 0

        if action == ACT_CHECK_SVCS:
            s.view = VIEW_SERVICES
            bad = next((i for i in range(NUM_COMPS) if not self._is_healthy(i)), NUM_COMPS)
            s.detail_code = bad
        elif action in (ACT_SELECT_0, ACT_SELECT_1, ACT_SELECT_2, ACT_SELECT_3):
            s.selected = action - ACT_SELECT_0
            s.view = VIEW_TERMINAL
            s.detail_code = 0 if self._is_healthy(s.selected) else 1
        elif action == ACT_OPEN_LOGS:
            s.view = VIEW_LOGS
            s.detail_code = 10 + s.faults[s.selected]
        elif action in (ACT_FIX_PORT, ACT_FIX_CONFIG, ACT_CHMOD, ACT_FIX_SYNTAX, ACT_CLEAR_CACHE):
            s.view = VIEW_TERMINAL
            expected_fix = FAULT_TO_FIX.get(s.faults[s.selected], -1)
            if action == expected_fix:
                s.faults[s.selected] = FAULT_NONE
                s.restarted[s.selected] = False
                s.tests_passed = False
                s.detail_code = 25
            else:
                s.last_ok = False
                s.detail_code = 26
        elif action == ACT_RESTART_SVC:
            s.view = VIEW_TERMINAL
            if s.faults[s.selected] != FAULT_NONE:
                s.last_ok = False
                s.detail_code = 27  # still broken
            elif not self._deps_healthy(s.selected):
                s.last_ok = False
                # Tell agent WHICH dependency failed!
                bad_dep = next(d for d in COMP_DEPS[s.selected] if not self._is_healthy(d))
                s.detail_code = 20 + bad_dep
            else:
                s.restarted[s.selected] = True
                s.detail_code = 28
        elif action == ACT_RUN_TESTS:
            s.view = VIEW_TESTS
            if all(self._is_healthy(i) for i in range(NUM_COMPS)):
                s.tests_passed = True
                s.detail_code = 29
            else:
                s.tests_passed = False
                s.last_ok = False
                bad = next(i for i in range(NUM_COMPS) if not self._is_healthy(i))
                s.detail_code = bad
        elif action == ACT_OPEN_BROWSER:
            s.view = VIEW_BROWSER
            s.detail_code = 1 if s.tests_passed else 0
        elif action == ACT_SUBMIT_UI:
            if s.view == VIEW_BROWSER and s.tests_passed:
                s.ui_submitted = True
                s.detail_code = 29
            else:
                s.last_ok = False
                s.detail_code = 26
        elif action == ACT_DONE:
            s.done = True
        else:
            s.last_ok = False

        solved = s.done and s.tests_passed and s.ui_submitted and all(self._is_healthy(i) for i in range(NUM_COMPS))
        terminated = s.done or (s.steps >= self.max_steps)
        return self.observe(), terminated, solved


def expert_policy_trajectory(faults: list[int]) -> list[tuple[list[int], int]]:
    """Generate a clean causal expert demonstration trajectory in MicroOSEnv."""
    env = MicroOSEnv(faults)
    obs = env.reset()
    traj: list[tuple[list[int], int]] = []

    def act(a: int):
        nonlocal obs
        traj.append((obs, a))
        obs, _, _ = env.step(a)

    # Check services to discover broken components in dependency order (0 -> 1 -> 2 -> 3)
    act(ACT_CHECK_SVCS)
    for comp in range(NUM_COMPS):
        if faults[comp] != FAULT_NONE:
            act(ACT_SELECT_0 + comp)
            act(ACT_OPEN_LOGS)
            act(FAULT_TO_FIX[faults[comp]])
            act(ACT_RESTART_SVC)
            act(ACT_CHECK_SVCS)

    act(ACT_RUN_TESTS)
    act(ACT_OPEN_BROWSER)
    act(ACT_SUBMIT_UI)
    act(ACT_DONE)
    return traj


def _sample_fault_profile(rng: random.Random, ood: bool) -> list[int]:
    faults = [FAULT_NONE] * NUM_COMPS
    all_faults = [FAULT_PORT, FAULT_CONFIG, FAULT_PERM, FAULT_SYNTAX, FAULT_CACHE]
    if not ood:
        # In-dist: 1 broken component (any of 0..3) OR 2 independent components (0 & 1)
        if rng.random() < 0.7:
            c = rng.randrange(NUM_COMPS)
            faults[c] = rng.choice(all_faults)
        else:
            faults[0] = rng.choice(all_faults)
            faults[1] = rng.choice(all_faults)
    else:
        # OOD: Compound 2-3 faults WITH dependency chains (e.g., Db + App, or Db + Auth + WebUI)
        k = rng.choice([2, 3])
        if k == 2:
            pair = rng.choice([(0, 2), (1, 2), (2, 3), (0, 3)])
            for c in pair:
                faults[c] = rng.choice(all_faults)
        else:
            triple = rng.choice([(0, 1, 2), (0, 2, 3), (1, 2, 3)])
            for c in triple:
                faults[c] = rng.choice(all_faults)
    return faults


def _build_traj_dataset(
    n_episodes: int,
    seed: int,
    ood: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[int]]]:
    """Pack expert trajectories into causal (tokens, targets, mask).

    Each step emits: obs[6 tokens] + [QUERY] -> predict op_tok(ACT_BASE + action) at QUERY position!
    """
    rng = random.Random(seed)
    episodes: list[tuple[list[int], list[int], list[float]]] = []
    profiles: list[list[int]] = []
    max_len = 0

    for _ in range(n_episodes):
        prof = _sample_fault_profile(rng, ood=ood)
        profiles.append(prof)
        traj = expert_policy_trajectory(prof)
        seq = [BOS]
        tgt = [PAD]
        msk = [0.0]
        for obs, a in traj:
            seq.extend(obs)
            tgt.extend([PAD] * len(obs))
            msk.extend([0.0] * len(obs))
            seq.append(QUERY)
            tgt.append(op_tok(ACT_BASE + a))
            msk.append(1.0)
        max_len = max(max_len, len(seq))
        episodes.append((seq, tgt, msk))

    tokens = torch.full((n_episodes, max_len), PAD, dtype=torch.long)
    targets = torch.full((n_episodes, max_len), PAD, dtype=torch.long)
    mask = torch.zeros((n_episodes, max_len), dtype=torch.float32)
    for i, (s, t, m) in enumerate(episodes):
        L = len(s)
        tokens[i, :L] = torch.tensor(s, dtype=torch.long)
        targets[i, :L] = torch.tensor(t, dtype=torch.long)
        mask[i, :L] = torch.tensor(m, dtype=torch.float32)

    return tokens, targets, mask, profiles


def _eval_live_rollouts(
    model: BaseArchitecture,
    profiles: list[list[int]],
    device: torch.device,
) -> tuple[float, float]:
    """Run live interactive closed-loop rollouts inside MicroOSEnv."""
    model.eval()
    solved_count = 0
    step_eff_sum = 0.0
    act_lo = op_tok(ACT_BASE)
    act_hi = op_tok(ACT_BASE + NUM_ACTIONS)

    with torch.no_grad():
        for prof in profiles:
            opt_steps = len(expert_policy_trajectory(prof))
            env = MicroOSEnv(prof, max_steps=max(20, opt_steps + 8))
            obs = env.reset()
            state = model.init_state(1, device)
            # Feed BOS
            _, state, _ = model.step(torch.tensor([BOS], dtype=torch.long, device=device), state)

            solved = False
            terminated = False
            while not terminated:
                # Stream observation tokens + QUERY causally
                for tok in obs:
                    _, state, _ = model.step(torch.tensor([tok], dtype=torch.long, device=device), state)
                logits, state, _ = model.step(torch.tensor([QUERY], dtype=torch.long, device=device), state)
                # Choose action from valid action slice
                action = int(logits[0, act_lo:act_hi].argmax().item())
                obs, terminated, solved = env.step(action)

            if solved:
                solved_count += 1
                step_eff_sum += min(1.0, opt_steps / max(env.state.steps, 1))

    n = max(len(profiles), 1)
    return solved_count / n, step_eff_sum / n


def run_computer_use_pillar(
    factory: Callable[[], BaseArchitecture],
    device: torch.device,
    train_budget_s: float = 12.0,
    seed: int = 42,
    sealed: bool = False,
) -> dict[str, float]:
    """Train and evaluate an architecture via live MicroOS interactive rollouts."""
    eval_offset = 100_000 if sealed else 0
    tr_tok, tr_tgt, tr_msk, _ = _build_traj_dataset(900, seed=seed + 101, ood=False)
    _, _, _, ev_in_profiles = _build_traj_dataset(80, seed=seed + 102 + eval_offset, ood=False)
    _, _, _, ev_ood_profiles = _build_traj_dataset(80, seed=seed + 103 + eval_offset, ood=True)

    torch.manual_seed(seed + 100)
    model = factory().to(device)
    opt = model.get_optimizer()
    model.train()

    batch_size = 32
    n_tr = tr_tok.size(0)
    rng = random.Random(seed + 110)
    t_start = time.perf_counter()
    step_idx = 0
    while (time.perf_counter() - t_start) < train_budget_s:
        idx = torch.tensor(rng.sample(range(n_tr), batch_size), dtype=torch.long)
        x = tr_tok[idx].to(device)
        y = tr_tgt[idx].to(device)
        m = tr_msk[idx].to(device)
        model.train_batch(x, y, m, opt)
        step_idx += 1
    train_wall = time.perf_counter() - t_start

    solve_in, eff_in = _eval_live_rollouts(model, ev_in_profiles, device)
    solve_ood, eff_ood = _eval_live_rollouts(model, ev_ood_profiles, device)
    step_eff = 0.5 * eff_in + 0.5 * eff_ood
    cu_score = 0.45 * solve_in + 0.35 * solve_ood + 0.20 * step_eff

    return {
        "computer_use_score": round(cu_score, 4),
        "os_solve_indist": round(solve_in, 4),
        "os_solve_ood": round(solve_ood, 4),
        "os_step_efficiency": round(step_eff, 4),
        "cu_train_steps": float(step_idx),
        "cu_train_wall_s": round(train_wall, 2),
    }
