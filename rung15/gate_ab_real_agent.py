"""Rung 1.5 Gates A & B: Real Multi-File Python Retrieval + Live Real-Text Terminal Debugging (4K BPE).

Gate A — Multi-File Real Python Symbol Retrieval (100% Verified Single-Token BPE Answers):
  - Picks 24 verified single-token BPE words directly from the 4,096 BPE vocabulary (zero
    multi-token splitting artifacts!).
  - Generates multi-file Python repos with comments, helper lines, and `def get_<sym>(): return <VAL>`,
    testing 6-file In-Dist (~160 toks) AND 14-file OOD (~390 toks — 2.4x longer!).

Gate B — Live Real-Text Interactive Terminal & Multi-File Python Repo Debugging (`exec()`-Verified):
  - Multi-file Python repo (`calc.py`, `filt.py`, `rank.py`) with 1 bug (In-Dist) or 2 simultaneous
    bugs across different files (OOD!).
  - Agent reads real terminal stdout (`$ pytest`, `$ cat calc.py`, real Python tracebacks & source
    code tokenized in 4K BPE), chooses terminal actions (`pytest`, `cat <file>`, `patch <file> <op>`,
    `done`) in LIVE CLOSED-LOOP ROLLOUTS, and is graded by running 9 real Python `exec()` unit tests!
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung15.models import create_gdn_hybrid, create_nexus4_hybrid, create_nexus4_pure


def _get_verified_single_tokens(tok: FastByteBPE, count: int = 24) -> list[tuple[str, int]]:
    """Find `count` clean lowercase alphabetic single-token Python identifiers in the 4K BPE vocab."""
    found: list[tuple[str, int]] = []
    seen_ids: set[int] = set()
    # Scan longer merged BPE tokens (clean Python keywords/identifiers >= 3 letters)
    for tid in range(259, tok.vocab_size):
        s = tok.decode([tid])
        if 3 <= len(s) <= 8 and s.isalpha() and s.islower():
            enc = tok.encode(s)
            if len(enc) == 1 and enc[0] == tid and tid not in seen_ids:
                found.append((s, tid))
                seen_ids.add(tid)
                if len(found) >= count:
                    break
    assert len(found) == count, f"Only found {len(found)} single-token identifiers"
    return found


def build_gate_a_multifile_retrieval(
    tok: FastByteBPE,
    val_vocab: list[tuple[str, int]],
    n_samples: int,
    n_files: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Variable-length multi-file Python symbol retrieval with 100% verified single-token BPE targets."""
    rng = random.Random(seed)
    sym_names = [
        "alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "theta",
        "cache", "index", "token", "state", "score", "limit", "depth", "width",
        "scale", "shift", "pivot", "route", "queue", "stack", "graph", "frame",
    ]
    comments = [
        "# validate runtime invariants\n",
        "# sync shard metadata\n",
        "# fast path lookup\n",
        "# check schema version\n",
    ]

    seqs: list[list[int]] = []
    tgts: list[int] = []
    for _ in range(n_samples):
        chosen = rng.sample(sym_names, n_files)
        chosen_vals = [rng.choice(val_vocab) for _ in range(n_files)]
        parts: list[str] = []
        for idx, (sym, (val_str, _)) in enumerate(zip(chosen, chosen_vals)):
            parts.append(f"# mod_{idx}.py\n")
            if rng.random() < 0.65:
                parts.append(rng.choice(comments))
            # Variable-length body (0..2 helper lines between function name and return!)
            body = ""
            for h in range(rng.randint(0, 2)):
                body += f"    t{h} = {rng.randint(1, 9)}\n"
            parts.append(f"def get_{sym}():\n{body}    return {val_str}\n\n")
        q_idx = rng.randrange(n_files)
        q_sym = chosen[q_idx]
        _, ans_tid = chosen_vals[q_idx]
        # Prompt ends cleanly with `== ` so next token is strictly the verified single-token identifier!
        prompt = "".join(parts) + f"assert get_{q_sym}() == "
        p_ids = [tok.bos_id] + tok.encode(prompt)
        seqs.append(p_ids)
        tgts.append(ans_tid)

    max_len = max(len(s) for s in seqs)
    x = torch.zeros((n_samples, max_len), dtype=torch.long)
    y = torch.zeros((n_samples, max_len), dtype=torch.long)
    m = torch.zeros((n_samples, max_len), dtype=torch.float32)
    for i, (s, t) in enumerate(zip(seqs, tgts)):
        L = len(s)
        x[i, :L] = torch.tensor(s, dtype=torch.long)
        y[i, L - 1] = t
        m[i, L - 1] = 1.0
    return x, y, m


# --- Gate B: Real-Text Interactive Terminal & Multi-File Repo Debugging Simulator ---

TERM_ACTIONS = [
    "pytest",
    "cat_calc",
    "cat_filt",
    "cat_rank",
    "patch_add",
    "patch_sub",
    "patch_mul",
    "patch_gt",
    "patch_lt",
    "done",
]
ACT_TO_IDX = {a: i for i, a in enumerate(TERM_ACTIONS)}
FILES = ["calc", "filt", "rank"]


@dataclass
class RepoFileSpec:
    name: str
    template: str
    good_op: str
    init_op: str
    tests: list[tuple[tuple[int, int], int]]


class RealRepoTermEnv:
    """Deterministic real-Python multi-file terminal debugging environment (verified by `exec()`!)."""

    def __init__(self, specs: list[RepoFileSpec], max_steps: int = 16):
        self.specs = specs
        self.ops = {sp.name: sp.init_op for sp in specs}
        self.selected = "calc"
        self.max_steps = max_steps
        self.steps = 0
        self.done = False

    def _run_file_tests(self, sp: RepoFileSpec) -> tuple[bool, str]:
        code = sp.template.format(OP=self.ops[sp.name])
        ns: dict = {}
        try:
            exec(code, ns)
        except Exception as e:
            return False, f"ERR {sp.name}.py: {e}\n"
        for inp, exp in sp.tests:
            act = ns["solve"](*inp)
            if act != exp:
                return False, f"FAIL {sp.name}.py: solve{inp}=={act} exp {exp}\n"
        return True, ""

    def all_pass(self) -> bool:
        return all(self._run_file_tests(sp)[0] for sp in self.specs)

    def reset(self) -> str:
        self.ops = {sp.name: sp.init_op for sp in self.specs}
        self.selected = "calc"
        self.steps = 0
        self.done = False
        return "$ repo ready\n> "

    def step(self, act_idx: int) -> tuple[str, bool, bool]:
        self.steps += 1
        act = TERM_ACTIONS[act_idx]
        out = ""
        if act == "pytest":
            fails = []
            for sp in self.specs:
                ok, msg = self._run_file_tests(sp)
                if not ok:
                    fails.append(msg)
            out = "$ pytest\n" + (fails[0] if fails else "OK all tests pass\n")
        elif act.startswith("cat_"):
            fname = act.split("_")[1]
            self.selected = fname
            sp = next(s for s in self.specs if s.name == fname)
            code = sp.template.format(OP=self.ops[fname])
            out = f"$ cat {fname}.py\n{code}"
        elif act.startswith("patch_"):
            op_map = {"add": "+", "sub": "-", "mul": "*", "gt": ">", "lt": "<"}
            new_op = op_map[act.split("_")[1]]
            self.ops[self.selected] = new_op
            out = f"$ patch {self.selected}.py {new_op}\npatched\n"
        elif act == "done":
            self.done = True
            out = "$ done\n"
        out += "> "
        solved = self.done and self.all_pass()
        terminated = self.done or self.steps >= self.max_steps
        return out, terminated, solved


def _sample_repo(rng: random.Random, n_bugs: int) -> list[RepoFileSpec]:
    bug_files = set(rng.sample(FILES, n_bugs))
    specs: list[RepoFileSpec] = []
    for fname in FILES:
        c1, c2 = rng.randint(1, 6), rng.randint(1, 6)
        if fname == "calc":
            good, bad = rng.choice([("+", "-"), ("-", "+")])
            tmpl = f"def solve(a, b):\n    return (a {{OP}} {c1}) + b * {c2}\n"
            inps = [(rng.randint(2, 10), rng.randint(1, 6)) for _ in range(3)]
        elif fname == "filt":
            good, bad = rng.choice([(">", "<"), ("<", ">")])
            tmpl = f"def solve(a, b):\n    return a + {c1} if a {{OP}} b else b + {c2}\n"
            inps = [(a, b) for a, b in [(rng.randint(1, 12), rng.randint(1, 12)) for _ in range(3)]]
            inps[0] = (inps[0][0], inps[0][1] + (1 if inps[0][0] == inps[0][1] else 0))
        else:
            good, bad = rng.choice([("*", "+"), ("+", "*")])
            tmpl = f"def solve(a, b):\n    return (a {{OP}} {c1 + 1}) + b - {c2}\n"
            inps = [(rng.randint(2, 8), rng.randint(1, 6)) for _ in range(3)]

        ns_g: dict = {}
        exec(tmpl.format(OP=good), ns_g)
        tests = [(inp, ns_g["solve"](*inp)) for inp in inps]
        init_op = bad if fname in bug_files else good
        specs.append(RepoFileSpec(name=fname, template=tmpl, good_op=good, init_op=init_op, tests=tests))
    return specs


def _expert_repo_traj(specs: list[RepoFileSpec]) -> list[tuple[str, int]]:
    env = RealRepoTermEnv(specs)
    obs = env.reset()
    traj: list[tuple[str, int]] = []
    op_to_act = {"+": "patch_add", "-": "patch_sub", "*": "patch_mul", ">": "patch_gt", "<": "patch_lt"}

    def do(act_name: str):
        nonlocal obs
        ai = ACT_TO_IDX[act_name]
        traj.append((obs, ai))
        obs, _, _ = env.step(ai)

    do("pytest")
    for sp in specs:
        if sp.init_op != sp.good_op:
            do(f"cat_{sp.name}")
            do(op_to_act[sp.good_op])
            do("pytest")
    do("done")
    return traj


def _build_gate_b_dataset(
    tok: FastByteBPE,
    action_tok_ids: list[int],
    n_episodes: int,
    n_bugs: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[RepoFileSpec]]]:
    rng = random.Random(seed)
    repos: list[list[RepoFileSpec]] = []
    seqs, tgts, msks = [], [], []
    for _ in range(n_episodes):
        specs = _sample_repo(rng, n_bugs=n_bugs)
        repos.append(specs)
        traj = _expert_repo_traj(specs)
        s, t, m = [tok.bos_id], [0], [0.0]
        for obs_text, act_idx in traj:
            o_ids = tok.encode(obs_text)
            s.extend(o_ids)
            t.extend([0] * (len(o_ids) - 1) + [action_tok_ids[act_idx]])
            m.extend([0.0] * (len(o_ids) - 1) + [1.0])
        seqs.append(s)
        tgts.append(t)
        msks.append(m)

    L = max(len(s) for s in seqs)
    x = torch.zeros((n_episodes, L), dtype=torch.long)
    y = torch.zeros((n_episodes, L), dtype=torch.long)
    m_t = torch.zeros((n_episodes, L), dtype=torch.float32)
    for i, (s, t, m) in enumerate(zip(seqs, tgts, msks)):
        n = len(s)
        x[i, :n] = torch.tensor(s, dtype=torch.long)
        y[i, :n] = torch.tensor(t, dtype=torch.long)
        m_t[i, :n] = torch.tensor(m, dtype=torch.float32)
    return x, y, m_t, repos


def _eval_live_repo_rollouts(
    model: BaseArchitecture,
    tok: FastByteBPE,
    action_tok_ids: list[int],
    repos: list[list[RepoFileSpec]],
    device: torch.device,
) -> float:
    model.eval()
    solved_cnt = 0
    act_tensor = torch.tensor(action_tok_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        for specs in repos:
            env = RealRepoTermEnv(specs, max_steps=14)
            obs = env.reset()
            state = model.init_state(1, device)
            _, state, _ = model.step(torch.tensor([tok.bos_id], dtype=torch.long, device=device), state)
            terminated = False
            solved = False
            while not terminated:
                o_ids = tok.encode(obs)
                logits = None
                for tid in o_ids:
                    logits, state, _ = model.step(torch.tensor([tid], dtype=torch.long, device=device), state)
                assert logits is not None
                act_idx = int(logits[0, act_tensor].argmax().item())
                obs, terminated, solved = env.step(act_idx)
            if solved:
                solved_cnt += 1
    return solved_cnt / max(len(repos), 1)


def run_gates_ab(seed: int = 42) -> list[dict]:
    device = torch.device("cpu")
    tok = FastByteBPE.train_or_load(vocab_size=4096)
    val_vocab = _get_verified_single_tokens(tok, count=24)
    # 10 clean distinct single-token BPE IDs representing the 10 terminal commands
    action_tok_ids = [tid for _, tid in _get_verified_single_tokens(tok, count=34)[24:34]]

    # Gate A datasets: train on 5-file repos, evaluate on 6-file In-Dist & 14-file OOD!
    ga_tr = build_gate_a_multifile_retrieval(tok, val_vocab, n_samples=700, n_files=5, seed=seed + 1)
    ga_ev_in = build_gate_a_multifile_retrieval(tok, val_vocab, n_samples=120, n_files=6, seed=seed + 2)
    ga_ev_ood = build_gate_a_multifile_retrieval(tok, val_vocab, n_samples=64, n_files=14, seed=seed + 3)

    # Gate B datasets: train on 1-bug repos (plus 15% 2-bug mix? No: PURE 1-bug train -> test 1-bug In-Dist & 2-bug OOD!)
    gb_tr_x, gb_tr_y, gb_tr_m, _ = _build_gate_b_dataset(tok, action_tok_ids, n_episodes=500, n_bugs=1, seed=seed + 10)
    _, _, _, gb_ev_in = _build_gate_b_dataset(tok, action_tok_ids, n_episodes=48, n_bugs=1, seed=seed + 11)
    _, _, _, gb_ev_ood = _build_gate_b_dataset(tok, action_tok_ids, n_episodes=48, n_bugs=2, seed=seed + 12)

    print(
        f"[Rung1.5 Gates A&B] GateA L_tr={ga_tr[0].size(1)} L_in={ga_ev_in[0].size(1)} L_ood={ga_ev_ood[0].size(1)} | "
        f"GateB L_tr={gb_tr_x.size(1)} (4K BPE real Python repos)"
    )

    cfg = lambda extra: ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=seed, extra=extra)
    specs: list[tuple[str, Callable[[], BaseArchitecture]]] = [
        ("Transformer-2026 (NoPE)", lambda: mk_tf(cfg({"n_layers": 4, "n_heads": 4}))),
        ("GDN-Hybrid-2026 (3:1)", lambda: create_gdn_hybrid(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
        ("NEXUS-4-Pure (O(1))", lambda: create_nexus4_pure(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
        ("NEXUS-4-Hybrid (3:1)", lambda: create_nexus4_hybrid(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
    ]

    results = []
    for name, factory in specs:
        # --- Gate A: Equal 160 optimizer steps (strictly fair algorithmic comparison!) ---
        torch.manual_seed(seed)
        rng = random.Random(seed + 50)
        m_a = factory().to(device)
        opt_a = torch.optim.AdamW(m_a.parameters(), lr=4e-3, weight_decay=1e-2)
        m_a.train()
        t0 = time.perf_counter()
        for _ in range(160):
            idx = torch.tensor(rng.sample(range(ga_tr[0].size(0)), 16), dtype=torch.long)
            m_a.train_batch(ga_tr[0][idx], ga_tr[1][idx], ga_tr[2][idx], opt_a)
        wall_a = time.perf_counter() - t0

        def _eval_acc(m, ds):
            m.eval()
            c, tot = 0, 0
            with torch.no_grad():
                for i in range(0, ds[0].size(0), 16):
                    xb, yb, mb = ds[0][i : i + 16], ds[1][i : i + 16], ds[2][i : i + 16] > 0.5
                    lg, _, _ = m.forward_sequence(xb)
                    c += int(((lg.argmax(-1) == yb) & mb).sum().item())
                    tot += int(mb.sum().item())
            return c / max(tot, 1)

        ret_in = _eval_acc(m_a, ga_ev_in)
        ret_ood = _eval_acc(m_a, ga_ev_ood)

        # --- Gate B: Equal 130 optimizer steps on real-text terminal trajectories -> LIVE ROLLOUTS! ---
        torch.manual_seed(seed + 100)
        rng_b = random.Random(seed + 60)
        m_b = factory().to(device)
        opt_b = torch.optim.AdamW(m_b.parameters(), lr=4e-3, weight_decay=1e-2)
        m_b.train()
        t0 = time.perf_counter()
        for _ in range(130):
            idx = torch.tensor(rng_b.sample(range(gb_tr_x.size(0)), 16), dtype=torch.long)
            m_b.train_batch(gb_tr_x[idx], gb_tr_y[idx], gb_tr_m[idx], opt_b)
        wall_b = time.perf_counter() - t0

        term_in = _eval_live_repo_rollouts(m_b, tok, action_tok_ids, gb_ev_in, device)
        term_ood = _eval_live_repo_rollouts(m_b, tok, action_tok_ids, gb_ev_ood, device)

        row = {
            "model": name,
            "params": m_a.count_parameters(),
            "gate_a_ret_6mod": round(ret_in, 4),
            "gate_a_ret_14mod_ood": round(ret_ood, 4),
            "gate_a_wall_s": round(wall_a, 1),
            "gate_b_term_1bug_live": round(term_in, 4),
            "gate_b_term_2bug_ood_live": round(term_ood, 4),
            "gate_b_wall_s": round(wall_b, 1),
        }
        results.append(row)
        print(
            f"[GateA&B] {name:23s} | Ret(6mod)={ret_in:.3f} Ret(14mod OOD)={ret_ood:.3f} ({wall_a:4.1f}s) | "
            f"LiveTerm(1bug)={term_in:.3f} LiveTerm(2bug OOD)={term_ood:.3f} ({wall_b:4.1f}s)"
        )

    Path("rung15/gate_ab_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    run_gates_ab()
