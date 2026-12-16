"""Pillar 1: Coding & Program Execution Benchmark (MiniProgVM).

Tests:
  1A. Stateful Code Execution Tracking (in-distribution L=10 ops & OOD length L=28 ops)
  1B. Execution-Verified Bug Localization & Surgical Patching (graded by running 3 unit tests!)
  1C. Sample Efficiency (20% data budget)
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
    PAD,
    QUERY,
    SEP,
    key_tok,
    op_tok,
    val_tok,
)

# MiniProgVM opcodes mapped into OP tokens 0..6
OP_SET = 0        # r[a] = b
OP_ADD = 1        # r[a] = (r[a] + b) % 16
OP_SUB = 2        # r[a] = (r[a] - b) % 16
OP_COPY = 3       # r[a] = r[b]
OP_ADD_REG = 4    # r[a] = (r[a] + r[b]) % 16
OP_IFZ_SET = 5    # if r[a] == 0: r[b] = c
OP_SWAP = 6       # r[a], r[b] = r[b], r[a]

NUM_REGS = 8
MOD_VAL = 16


@dataclass(frozen=True)
class Instr:
    op: int
    a: int
    b: int
    c: int = 0


def execute_program(prog: list[Instr], init_regs: list[int] | None = None) -> list[int]:
    """Deterministic MiniProgVM interpreter."""
    regs = list(init_regs) if init_regs is not None else [0] * NUM_REGS
    for ins in prog:
        if ins.op == OP_SET:
            regs[ins.a] = ins.b % MOD_VAL
        elif ins.op == OP_ADD:
            regs[ins.a] = (regs[ins.a] + ins.b) % MOD_VAL
        elif ins.op == OP_SUB:
            regs[ins.a] = (regs[ins.a] - ins.b) % MOD_VAL
        elif ins.op == OP_COPY:
            regs[ins.a] = regs[ins.b]
        elif ins.op == OP_ADD_REG:
            regs[ins.a] = (regs[ins.a] + regs[ins.b]) % MOD_VAL
        elif ins.op == OP_IFZ_SET:
            if regs[ins.a] == 0:
                regs[ins.b] = ins.c % MOD_VAL
        elif ins.op == OP_SWAP:
            regs[ins.a], regs[ins.b] = regs[ins.b], regs[ins.a]
    return regs


def encode_instr(ins: Instr) -> list[int]:
    """Encode one instruction as a 4-token frame [OP, arg1, arg2, arg3]."""
    t_op = op_tok(ins.op)
    if ins.op in (OP_SET, OP_ADD, OP_SUB):
        return [t_op, key_tok(ins.a), val_tok(ins.b), PAD]
    if ins.op in (OP_COPY, OP_ADD_REG, OP_SWAP):
        return [t_op, key_tok(ins.a), key_tok(ins.b), PAD]
    # OP_IFZ_SET
    return [t_op, key_tok(ins.a), key_tok(ins.b), val_tok(ins.c)]


def _sample_program(rng: random.Random, n_instr: int, n_regs: int = NUM_REGS) -> list[Instr]:
    prog: list[Instr] = []
    # Seed initial registers with SET so state is rich
    init_k = min(3, n_instr)
    chosen = rng.sample(range(n_regs), init_k)
    for r in chosen:
        prog.append(Instr(OP_SET, r, rng.randrange(MOD_VAL)))
    while len(prog) < n_instr:
        op = rng.choices(
            [OP_SET, OP_ADD, OP_SUB, OP_COPY, OP_ADD_REG, OP_IFZ_SET, OP_SWAP],
            weights=[2, 3, 3, 2, 2, 2, 2],
        )[0]
        a = rng.randrange(n_regs)
        if op in (OP_SET, OP_ADD, OP_SUB):
            b = rng.randrange(1, MOD_VAL)
            prog.append(Instr(op, a, b))
        elif op in (OP_COPY, OP_ADD_REG, OP_SWAP):
            b = rng.randrange(n_regs)
            while b == a:
                b = rng.randrange(n_regs)
            prog.append(Instr(op, a, b))
        else:
            b = rng.randrange(n_regs)
            c = rng.randrange(MOD_VAL)
            prog.append(Instr(OP_IFZ_SET, a, b, c))
    return prog


def build_exec_dataset(
    n_samples: int,
    min_ops: int,
    max_ops: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (tokens, targets, mask) for stateful execution tracking.

    Sequence format:
      [BOS] + 4*n_ops instruction tokens + [QUERY, key_tok(q_reg)]
      Target at the final position (key_tok(q_reg)) is val_tok(final_regs[q_reg]).
    """
    rng = random.Random(seed)
    max_len = 1 + 4 * max_ops + 2
    tokens = torch.full((n_samples, max_len), PAD, dtype=torch.long)
    targets = torch.full((n_samples, max_len), PAD, dtype=torch.long)
    mask = torch.zeros((n_samples, max_len), dtype=torch.float32)

    for i in range(n_samples):
        n_ops = rng.randint(min_ops, max_ops)
        prog = _sample_program(rng, n_ops)
        regs = execute_program(prog)
        # Query a register that was actually touched by the program
        touched = list({ins.a for ins in prog} | {ins.b for ins in prog if ins.op in (OP_SWAP, OP_IFZ_SET)})
        q_reg = rng.choice(touched)

        seq = [BOS]
        for ins in prog:
            seq.extend(encode_instr(ins))
        seq.extend([QUERY, key_tok(q_reg)])
        L = len(seq)
        tokens[i, :L] = torch.tensor(seq, dtype=torch.long)
        targets[i, L - 1] = val_tok(regs[q_reg])
        mask[i, L - 1] = 1.0

    return tokens, targets, mask


@dataclass
class BugRepairCase:
    buggy_prog: list[Instr]
    bug_line: int
    fixed_instr: Instr
    target_reg: int
    tests: list[tuple[list[int], int]]  # [(init_regs, expected_val), ...]
    seq: list[int]
    query_positions: tuple[int, int]  # (pos_for_line, pos_for_op)


def _generate_bug_cases(n_samples: int, n_ops: int, seed: int) -> list[BugRepairCase]:
    """Generate real semantic bug-localization & opcode-repair cases with 3 unit tests.

    Bug types (semantically verifiable across 3 independent input states):
      - ADD <-> SUB confusion on one line affecting target_reg
      - SET(val) corrupted to SET((val + 1) % 16) -> fixed back via ADD/SUB or op swap
    Specifically, we keep repairs crisp and unambiguous:
      Inject an opcode swap among {OP_ADD, OP_SUB, OP_COPY, OP_SWAP} or {OP_ADD <-> OP_SUB}
      that causes Test 0 to fail AND where the original opcode passes all 3 unit tests.
    """
    rng = random.Random(seed)
    cases: list[BugRepairCase] = []
    attempts = 0
    while len(cases) < n_samples and attempts < n_samples * 25:
        attempts += 1
        # Build a clean 5-line arithmetic/dataflow program with active register dependencies
        prog: list[Instr] = []
        target_reg = rng.randrange(4)
        for line_idx in range(n_ops):
            op = rng.choice([OP_ADD, OP_SUB, OP_COPY, OP_ADD_REG])
            a = target_reg if line_idx == n_ops - 1 else rng.randrange(4)
            if op in (OP_ADD, OP_SUB):
                b = rng.randrange(1, 8)
            else:
                b = rng.randrange(4)
                while b == a:
                    b = rng.randrange(4)
            prog.append(Instr(op, a, b))

        # Pick a line and mutate its opcode to a compatible wrong opcode
        bug_line = rng.randrange(n_ops)
        orig = prog[bug_line]
        if orig.op == OP_ADD:
            buggy_op = OP_SUB
        elif orig.op == OP_SUB:
            buggy_op = OP_ADD
        elif orig.op == OP_COPY:
            buggy_op = OP_ADD_REG
        else:
            buggy_op = OP_COPY
        buggy_prog = list(prog)
        buggy_prog[bug_line] = Instr(buggy_op, orig.a, orig.b, orig.c)

        # Create 3 unit tests; require Test 0 to expose the bug clearly
        tests: list[tuple[list[int], int]] = []
        test0_exposed = False
        for t_i in range(3):
            init = [rng.randrange(MOD_VAL) for _ in range(NUM_REGS)]
            exp = execute_program(prog, init)[target_reg]
            act = execute_program(buggy_prog, init)[target_reg]
            if t_i == 0 and act != exp:
                test0_exposed = True
            tests.append((init, exp))

        if not test0_exposed:
            continue

        # Encode sequence:
        # [BOS] + [key_tok(line_i), encode_instr(buggy_prog[line_i])] for each line
        # + [SEP, key_tok(target_reg), val_tok(init0[0..3]), val_tok(exp0), val_tok(act0)]
        # + [QUERY, KEY_0 (predict bug_line), KEY_1 (predict fixed_op)]
        init0, exp0 = tests[0]
        act0 = execute_program(buggy_prog, init0)[target_reg]
        seq = [BOS]
        for idx, ins in enumerate(buggy_prog):
            seq.append(key_tok(idx))
            seq.extend(encode_instr(ins))
        seq.append(SEP)
        seq.append(key_tok(target_reg))
        for r_i in range(4):
            seq.append(val_tok(init0[r_i]))
        seq.append(val_tok(exp0))
        seq.append(val_tok(act0))
        seq.append(QUERY)
        pos_line = len(seq) - 1  # predict key_tok(bug_line) here
        seq.append(key_tok(bug_line))  # teacher-forced during train; autoregressive at eval
        pos_op = len(seq) - 1  # predict op_tok(orig.op) here

        cases.append(
            BugRepairCase(
                buggy_prog=buggy_prog,
                bug_line=bug_line,
                fixed_instr=orig,
                target_reg=target_reg,
                tests=tests,
                seq=seq,
                query_positions=(pos_line, pos_op),
            )
        )
    return cases


def _cases_to_tensors(cases: list[BugRepairCase]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(c.seq) for c in cases)
    n = len(cases)
    tokens = torch.full((n, max_len), PAD, dtype=torch.long)
    targets = torch.full((n, max_len), PAD, dtype=torch.long)
    mask = torch.zeros((n, max_len), dtype=torch.float32)

    for i, c in enumerate(cases):
        L = len(c.seq)
        tokens[i, :L] = torch.tensor(c.seq, dtype=torch.long)
        pos_line, pos_op = c.query_positions
        targets[i, pos_line] = key_tok(c.bug_line)
        targets[i, pos_op] = op_tok(c.fixed_instr.op)
        mask[i, pos_line] = 1.0
        mask[i, pos_op] = 1.0
    return tokens, targets, mask


def _eval_exec_accuracy(
    model: BaseArchitecture,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, tokens.size(0), batch_size):
            x = tokens[start : start + batch_size].to(device)
            y = targets[start : start + batch_size].to(device)
            m = mask[start : start + batch_size].to(device) > 0.5
            logits, _, _ = model.forward_sequence(x)
            preds = logits.argmax(dim=-1)
            correct += int(((preds == y) & m).sum().item())
            total += int(m.sum().item())
    return correct / max(total, 1)


def _eval_bug_patch_execution(
    model: BaseArchitecture,
    cases: list[BugRepairCase],
    device: torch.device,
) -> float:
    """Autoregressively predict (bug_line, fixed_op), apply patch, and execute all 3 unit tests!"""
    model.eval()
    passed = 0
    n_ops = len(cases[0].buggy_prog)
    valid_ops = {OP_ADD, OP_SUB, OP_COPY, OP_ADD_REG}

    with torch.no_grad():
        for c in cases:
            pos_line, _ = c.query_positions
            prefix = torch.tensor([c.seq[: pos_line + 1]], dtype=torch.long, device=device)
            logits, state, _ = model.forward_sequence(prefix)
            # Restrict line prediction to valid key tokens
            line_logits = logits[0, -1]
            pred_line_tok = int(line_logits.argmax().item())
            pred_line = pred_line_tok - key_tok(0)

            # Feed predicted line token to get opcode prediction causally
            next_tok = torch.tensor([pred_line_tok], dtype=torch.long, device=device)
            op_logits, _, _ = model.step(next_tok, state)
            pred_op_tok = int(op_logits[0].argmax().item())
            pred_op = pred_op_tok - op_tok(0)

            if not (0 <= pred_line < n_ops) or pred_op not in valid_ops:
                continue

            # Apply predicted patch to the actual buggy AST and run ALL 3 unit tests
            patched = list(c.buggy_prog)
            old_ins = patched[pred_line]
            # Validate operand compatibility (ADD/SUB expect val arg, COPY/ADD_REG expect reg arg)
            if pred_op in (OP_COPY, OP_ADD_REG) and not (0 <= old_ins.b < NUM_REGS):
                continue
            patched[pred_line] = Instr(pred_op, old_ins.a, old_ins.b, old_ins.c)

            all_pass = True
            for init_regs, expected in c.tests:
                if execute_program(patched, init_regs)[c.target_reg] != expected:
                    all_pass = False
                    break
            if all_pass:
                passed += 1

    return passed / max(len(cases), 1)


def run_coding_pillar(
    factory: Callable[[], BaseArchitecture],
    device: torch.device,
    train_budget_s: float = 14.0,
    seed: int = 42,
    sealed: bool = False,
) -> dict[str, float]:
    """Train and evaluate an architecture on Pillar 1 (Coding & Program Execution)."""
    eval_seed_offset = 100_000 if sealed else 0
    ood_ops = 32 if sealed else 24

    # Datasets
    tr_exec = build_exec_dataset(1600, min_ops=4, max_ops=10, seed=seed + 1)
    ev_exec_in = build_exec_dataset(256, min_ops=10, max_ops=10, seed=seed + 2 + eval_seed_offset)
    ev_exec_ood = build_exec_dataset(256, min_ops=ood_ops, max_ops=ood_ops, seed=seed + 3 + eval_seed_offset)

    tr_bug_cases = _generate_bug_cases(1200, n_ops=5, seed=seed + 4)
    ev_bug_cases = _generate_bug_cases(160, n_ops=5, seed=seed + 5 + eval_seed_offset)
    tr_bug = _cases_to_tensors(tr_bug_cases)

    # Jointly train one model across execution tracking + bug repair within strict wall-clock budget
    torch.manual_seed(seed)
    model = factory().to(device)
    opt = model.get_optimizer()
    model.train()

    batch_size = 32
    t_start = time.perf_counter()
    step_idx = 0
    n_exec = tr_exec[0].size(0)
    n_bug = tr_bug[0].size(0)
    rng = random.Random(seed + 10)

    while (time.perf_counter() - t_start) < train_budget_s:
        if step_idx % 2 == 0:
            idx = torch.tensor(rng.sample(range(n_exec), batch_size), dtype=torch.long)
            x, y, m = tr_exec[0][idx].to(device), tr_exec[1][idx].to(device), tr_exec[2][idx].to(device)
        else:
            idx = torch.tensor(rng.sample(range(n_bug), batch_size), dtype=torch.long)
            x, y, m = tr_bug[0][idx].to(device), tr_bug[1][idx].to(device), tr_bug[2][idx].to(device)
        model.train_batch(x, y, m, opt)
        step_idx += 1

    train_wall = time.perf_counter() - t_start
    exec_in = _eval_exec_accuracy(model, *ev_exec_in, device=device)
    exec_ood = _eval_exec_accuracy(model, *ev_exec_ood, device=device)
    bug_pass = _eval_bug_patch_execution(model, ev_bug_cases, device=device)

    # Sample-efficiency probe: fresh model trained on ONLY 20% of data for 35% of budget
    torch.manual_seed(seed + 77)
    low_model = factory().to(device)
    low_opt = low_model.get_optimizer()
    low_model.train()
    n_exec_20 = max(batch_size, n_exec // 5)
    t_low = time.perf_counter()
    low_budget = max(2.5, train_budget_s * 0.35)
    while (time.perf_counter() - t_low) < low_budget:
        idx = torch.tensor(rng.sample(range(n_exec_20), batch_size), dtype=torch.long)
        x, y, m = tr_exec[0][idx].to(device), tr_exec[1][idx].to(device), tr_exec[2][idx].to(device)
        low_model.train_batch(x, y, m, low_opt)
    exec_low_data = _eval_exec_accuracy(low_model, *ev_exec_in, device=device)

    coding_score = 0.45 * exec_in + 0.25 * exec_ood + 0.30 * bug_pass
    return {
        "coding_score": round(coding_score, 4),
        "exec_state_indist": round(exec_in, 4),
        "exec_state_ood_len": round(exec_ood, 4),
        "bug_patch_exec_pass": round(bug_pass, 4),
        "coding_sample_eff_20pct": round(exec_low_data, 4),
        "coding_train_steps": float(step_idx),
        "coding_train_wall_s": round(train_wall, 2),
    }
