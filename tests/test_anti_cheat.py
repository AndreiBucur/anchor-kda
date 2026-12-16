"""Unit tests verifying benchmark determinism, expert solvability, and anti-cheat checks."""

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
import random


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
        # Original fixed instruction must pass all 3 unit tests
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
