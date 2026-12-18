"""Anti-cheat, causality, determinism, and archived Rung-0 harness verification tests.

Verifies:
  1. Strict autoregressive causality (zero future-token leakage) on `AnchorKDA`,
     `AnchorGDN`, and `KimiKDAHybrid` with active `v_0` gating.
  2. Step-0 exact identity initialization of the zero-initialized `v_0` residual.
  3. Deterministic seed repeatability and scoped RNG isolation of model factories.
  4. Process-independent MD5 train/validation split determinism (`_is_val_hash`).
  5. Archived Rung-0 benchmark determinism and expert solvability (`bench/tasks/`).
"""

from __future__ import annotations

import hashlib
import random

import pytest
import torch

from anchor_kda import AnchorGDN, AnchorKDA, KimiKDAHybrid, create_anchor_gdn, create_anchor_kda
from bench.protocol import ArchConfig
from bench.tasks.coding_exec import (
    Instr,
    OP_ADD,
    OP_SET,
    OP_SWAP,
    _generate_bug_cases,
    build_exec_dataset,
    execute_program,
)
from bench.tasks.computer_sim import MicroOSEnv, _sample_fault_profile, expert_policy_trajectory
from bench.tasks.memory_stress import build_overwrite_recall_dataset
from rung2_gpu.run_plan1_58m import _is_val_hash


def _tiny_cfg(seed: int = 17, **extra_overrides) -> ArchConfig:
    extra = {
        "n_layers": 4,
        "n_heads": 2,
        "d_k": 32,
        "d_v": 32,
        "kda_chunk_size": 16,
        "logn_ref_len": 32,
    }
    extra.update(extra_overrides)
    return ArchConfig(vocab_size=128, d_model=64, max_params=10_000_000, seed=seed, extra=extra)


@pytest.mark.parametrize("cls", [KimiKDAHybrid, AnchorKDA, AnchorGDN])
def test_strict_causality_no_future_leakage(cls):
    """Perturbing tokens at positions >= cut must not affect any logit at positions < cut."""
    torch.manual_seed(11)
    model = cls(_tiny_cfg()).eval()
    # Open v0 gates so any accidental non-causal leak through the v0 residual is exposed.
    with torch.no_grad():
        for blk in model.blocks:
            if hasattr(blk, "gates_proj_v0"):
                blk.gates_proj_v0.weight.normal_(std=0.2)
                blk.gates_proj_v0.bias.uniform_(-0.3, 0.3)

    x = torch.randint(0, 128, (2, 48))
    x_mut = x.clone()
    cut = 23
    x_mut[:, cut:] = (x_mut[:, cut:] + 7) % 128

    with torch.no_grad():
        y, _, _ = model.forward_sequence(x, state=None)
        y_mut, _, _ = model.forward_sequence(x_mut, state=None)

    torch.testing.assert_close(y[:, :cut], y_mut[:, :cut], atol=1e-6, rtol=0.0)
    assert not torch.equal(y[:, cut:], y_mut[:, cut:])


@pytest.mark.parametrize("factory", [create_anchor_kda, create_anchor_gdn])
def test_v0_zero_init_exact_step0_identity(factory):
    """Enabling only zero-initialized `v_0` preserves exact step-0 logits."""
    ov_base = {
        "vocab_size": 128,
        "d_model": 64,
        "n_layers": 4,
        "n_heads": 2,
        "d_k": 32,
        "d_v": 32,
        "use_gated_v0": False,
        "use_logn_mla": False,
        "use_logn_attn": False,
        "use_householder": False,
    }
    ov_v0 = dict(ov_base, use_gated_v0=True)
    m_base = factory("20m", seed=42, chunk_size=16, overrides=ov_base).eval()
    m_v0 = factory("20m", seed=42, chunk_size=16, overrides=ov_v0).eval()

    x = torch.randint(0, 128, (2, 32))
    with torch.no_grad():
        y_base, _, _ = m_base(x)
        y_v0, _, _ = m_v0(x)
    torch.testing.assert_close(y_base, y_v0, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("factory", [create_anchor_kda, create_anchor_gdn])
def test_deterministic_seed_repeatability_and_rng_isolation(factory):
    """Repeated factory calls with the same seed match bitwise and leave global RNG untouched."""
    ov = {"vocab_size": 128, "d_model": 64, "n_layers": 4, "n_heads": 2, "d_k": 32, "d_v": 32}
    rng_before = torch.random.get_rng_state()
    m1 = factory("20m", seed=137, chunk_size=16, overrides=ov).eval()
    rng_mid = torch.random.get_rng_state()
    m2 = factory("20m", seed=137, chunk_size=16, overrides=ov).eval()
    assert torch.equal(rng_before, rng_mid)
    assert m1.state_dict().keys() == m2.state_dict().keys()
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k]), k


def test_md5_val_split_process_independent():
    """Train/val split helper relies on fixed MD5 hashing rather than process-salted hash()."""
    for key in ("org/repo_alpha", "org/repo_beta", "doc-0001", "doc-9999", "codeparrot/sample"):
        expected = (int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 20) == 0
        assert _is_val_hash(key, mod=20) is expected


# --- Archived Rung-0 benchmark harness sanity checks (`bench/tasks/`) ---


def test_miniprog_vm_execution():
    prog = [Instr(OP_SET, 0, 5), Instr(OP_ADD, 0, 4), Instr(OP_SET, 1, 2), Instr(OP_SWAP, 0, 1)]
    regs = execute_program(prog)
    assert regs[0] == 2
    assert regs[1] == 9


def test_coding_datasets_and_bug_cases():
    tok, tgt, msk = build_exec_dataset(16, 4, 10, seed=1)
    assert tok.shape == tgt.shape == msk.shape
    assert int(msk.sum().item()) == 16

    cases = _generate_bug_cases(16, n_ops=5, seed=2)
    assert len(cases) == 16
    for c in cases:
        fixed = list(c.buggy_prog)
        fixed[c.bug_line] = c.fixed_instr
        for init_regs, exp in c.tests:
            assert execute_program(fixed, init_regs)[c.target_reg] == exp


def test_micro_os_expert_solves_indist_and_ood():
    rng = random.Random(42)
    for ood in (False, True):
        for _ in range(30):
            prof = _sample_fault_profile(rng, ood=ood)
            traj = expert_policy_trajectory(prof)
            env = MicroOSEnv(prof, max_steps=len(traj) + 2)
            env.reset()
            solved = False
            for _, act in traj:
                _, done, solved = env.step(act)
            assert done and solved, f"Expert failed on ood={ood}, prof={prof}"


def test_memory_overwrite_recall_shape():
    tok, tgt, msk = build_overwrite_recall_dataset(8, seq_len=128, n_keys=16, seed=7)
    assert tok.shape == (8, 128)
    assert (msk.sum(dim=1) >= 2).all()
