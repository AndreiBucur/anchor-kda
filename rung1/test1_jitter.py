"""Rung 1 Test 1: Variable-Length / Jittered-Frame Stress Test (Anti-Overfit Check).

Inserts random variable-length noise/comment/padding tokens (0..max_jitter) BETWEEN
tokens of `[OP, arg1, arg2, arg3]` (Coding Exec) and `[OP_BIND, key, val]` (Overwrite Recall)
to test whether 4-5 tap causal echo windows genuinely generalize or collapse when
fixed token spacing is broken!

Tests BOTH:
  - Zero-shot jitter (trained on fixed spacing, evaluated on jittered spacing)
  - Trained-with-jitter (trained on variable 0..4 jitter spacing, evaluated on 0..4 & OOD 0..7 jitter)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable

import torch

from bench.protocol import ArchConfig, BaseArchitecture
from bench.run_eval import load_model_factory
from bench.tasks.coding_exec import (
    OP_IFZ_SET,
    OP_SWAP,
    _sample_program,
    build_exec_dataset,
    encode_instr,
    execute_program,
)
from bench.tasks.memory_stress import OP_BIND, build_overwrite_recall_dataset
from bench.vocab import BOS, PAD, QUERY, key_tok, sym_tok, val_tok


def build_jittered_exec_dataset(
    n_samples: int,
    min_ops: int,
    max_ops: int,
    max_jitter: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coding execution with 0..max_jitter random noise tokens injected BETWEEN every instruction token!"""
    rng = random.Random(seed)
    seqs: list[list[int]] = []
    tgts: list[int] = []
    max_len = 0

    for _ in range(n_samples):
        n_ops = rng.randint(min_ops, max_ops)
        prog = _sample_program(rng, n_ops)
        regs = execute_program(prog)
        touched = list({ins.a for ins in prog} | {ins.b for ins in prog if ins.op in (OP_SWAP, OP_IFZ_SET)})
        q_reg = rng.choice(touched)

        seq = [BOS]
        for ins in prog:
            frame = [tok for tok in encode_instr(ins) if tok != PAD]
            for tok in frame:
                seq.append(tok)
                if max_jitter > 0:
                    j = rng.randint(0, max_jitter)
                    for _ in range(j):
                        seq.append(sym_tok(rng.randrange(20)))
        seq.append(QUERY)
        if max_jitter > 0:
            for _ in range(rng.randint(0, min(2, max_jitter))):
                seq.append(sym_tok(rng.randrange(20)))
        seq.append(key_tok(q_reg))
        max_len = max(max_len, len(seq))
        seqs.append(seq)
        tgts.append(val_tok(regs[q_reg]))

    tokens = torch.full((n_samples, max_len), PAD, dtype=torch.long)
    targets = torch.full((n_samples, max_len), PAD, dtype=torch.long)
    mask = torch.zeros((n_samples, max_len), dtype=torch.float32)
    for i, (s, y) in enumerate(zip(seqs, tgts)):
        L = len(s)
        tokens[i, :L] = torch.tensor(s, dtype=torch.long)
        targets[i, L - 1] = y
        mask[i, L - 1] = 1.0
    return tokens, targets, mask


def build_jittered_recall_dataset(
    n_samples: int,
    n_events: int,
    n_keys: int,
    max_jitter: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overwrite recall where 0..max_jitter noise tokens appear INSIDE `[OP_BIND, key, val]` triples!"""
    rng = random.Random(seed)
    seqs: list[list[int]] = []
    tgt_seqs: list[list[int]] = []
    msk_seqs: list[list[float]] = []
    max_len = 0

    for _ in range(n_samples):
        store: dict[int, int] = {}
        seq = [BOS]
        tgt = [PAD]
        msk = [0.0]

        def add_jitter(cap: int = max_jitter):
            if cap <= 0:
                return
            for _ in range(rng.randint(0, cap)):
                seq.append(sym_tok(rng.randrange(20)))
                tgt.append(PAD)
                msk.append(0.0)

        ancient_k = rng.randrange(n_keys)
        ancient_v = rng.randrange(16)
        store[ancient_k] = ancient_v
        seq.append(OP_BIND); tgt.append(PAD); msk.append(0.0); add_jitter()
        seq.append(key_tok(ancient_k)); tgt.append(PAD); msk.append(0.0); add_jitter()
        seq.append(val_tok(ancient_v)); tgt.append(PAD); msk.append(0.0); add_jitter()

        overwritten: list[int] = []
        for _ in range(n_events):
            k = rng.randrange(n_keys)
            while k == ancient_k:
                k = rng.randrange(n_keys)
            v = rng.randrange(16)
            if k in store and store[k] != v:
                overwritten.append(k)
            store[k] = v
            seq.append(OP_BIND); tgt.append(PAD); msk.append(0.0); add_jitter()
            seq.append(key_tok(k)); tgt.append(PAD); msk.append(0.0); add_jitter()
            seq.append(val_tok(v)); tgt.append(PAD); msk.append(0.0); add_jitter()

        # Final 2 queries (ancient + overwritten) with jitter between QUERY and key!
        ow_k = rng.choice(overwritten) if overwritten else rng.choice(list(store.keys()))
        for qk in (ancient_k, ow_k):
            seq.append(QUERY); tgt.append(PAD); msk.append(0.0); add_jitter(min(2, max_jitter))
            seq.append(key_tok(qk)); tgt.append(val_tok(store[qk])); msk.append(1.0)
            add_jitter(1)

        max_len = max(max_len, len(seq))
        seqs.append(seq); tgt_seqs.append(tgt); msk_seqs.append(msk)

    tokens = torch.full((n_samples, max_len), PAD, dtype=torch.long)
    targets = torch.full((n_samples, max_len), PAD, dtype=torch.long)
    mask = torch.zeros((n_samples, max_len), dtype=torch.float32)
    for i, (s, t, m) in enumerate(zip(seqs, tgt_seqs, msk_seqs)):
        L = len(s)
        tokens[i, :L] = torch.tensor(s, dtype=torch.long)
        targets[i, :L] = torch.tensor(t, dtype=torch.long)
        mask[i, :L] = torch.tensor(m, dtype=torch.float32)
    return tokens, targets, mask


def _eval_acc(model: BaseArchitecture, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, x.size(0), 32):
            xb, yb, mb = x[i : i + 32].to(device), y[i : i + 32].to(device), m[i : i + 32].to(device) > 0.5
            logits, _, _ = model.forward_sequence(xb)
            correct += int(((logits.argmax(-1) == yb) & mb).sum().item())
            total += int(mb.sum().item())
    return correct / max(total, 1)


def _train_budget(
    factory: Callable[[], BaseArchitecture],
    tr_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    budget_s: float,
    seed: int,
    device: torch.device,
) -> tuple[BaseArchitecture, int]:
    torch.manual_seed(seed)
    model = factory().to(device)
    opt = model.get_optimizer()
    model.train()
    rng = random.Random(seed + 1)
    n = tr_data[0].size(0)
    t0 = time.perf_counter()
    steps = 0
    while (time.perf_counter() - t0) < budget_s:
        idx = torch.tensor(rng.sample(range(n), 32), dtype=torch.long)
        model.train_batch(tr_data[0][idx].to(device), tr_data[1][idx].to(device), tr_data[2][idx].to(device), opt)
        steps += 1
    return model, steps


def run_test1_jitter(candidates: list[tuple[str, str]], budget_s: float = 10.0, seed: int = 42) -> list[dict]:
    device = torch.device("cpu")
    # Datasets
    # A. Recall: Fixed vs Trained-with-Jitter(0..4) -> Eval Fixed, Jitter(0..3), Jitter(0..6 OOD!)
    rec_tr_fix = build_overwrite_recall_dataset(1000, seq_len=64, n_keys=16, seed=seed + 10)
    rec_ev_fix = build_overwrite_recall_dataset(160, seq_len=64, n_keys=16, seed=seed + 11)
    rec_ev_jit3 = build_jittered_recall_dataset(160, n_events=8, n_keys=16, max_jitter=3, seed=seed + 12)

    rec_tr_jit4 = build_jittered_recall_dataset(1000, n_events=8, n_keys=16, max_jitter=4, seed=seed + 13)
    rec_ev_jit4 = build_jittered_recall_dataset(160, n_events=8, n_keys=16, max_jitter=4, seed=seed + 14)
    rec_ev_jit7_ood = build_jittered_recall_dataset(128, n_events=10, n_keys=16, max_jitter=7, seed=seed + 15)

    # B. Coding Exec: Trained with Jitter(0..3) -> Eval Jitter(0..3) & Jitter(0..6 OOD!)
    cod_tr_jit3 = build_jittered_exec_dataset(1000, min_ops=4, max_ops=8, max_jitter=3, seed=seed + 20)
    cod_ev_jit3 = build_jittered_exec_dataset(160, min_ops=6, max_ops=8, max_jitter=3, seed=seed + 21)
    cod_ev_jit6_ood = build_jittered_exec_dataset(160, min_ops=8, max_ops=10, max_jitter=6, seed=seed + 22)

    results = []
    for tag, mod_path in candidates:
        factory = load_model_factory(mod_path, ArchConfig(seed=seed))
        # 1. Zero-shot jitter collapse test on recall
        m_fix, st_fix = _train_budget(factory, rec_tr_fix, budget_s * 0.7, seed, device)
        r_fix = _eval_acc(m_fix, *rec_ev_fix, device)
        r_zs_jit3 = _eval_acc(m_fix, *rec_ev_jit3, device)

        # 2. Trained-with-jitter recall (tests whether 4-5 tap windows break when gaps reach 0..4 and OOD 0..7!)
        m_jit, st_jit = _train_budget(factory, rec_tr_jit4, budget_s, seed + 100, device)
        r_tr_jit4 = _eval_acc(m_jit, *rec_ev_jit4, device)
        r_tr_jit7 = _eval_acc(m_jit, *rec_ev_jit7_ood, device)

        # 3. Trained-with-jitter coding exec
        m_cod, st_cod = _train_budget(factory, cod_tr_jit3, budget_s, seed + 200, device)
        c_jit3 = _eval_acc(m_cod, *cod_ev_jit3, device)
        c_jit6 = _eval_acc(m_cod, *cod_ev_jit6_ood, device)

        row = {
            "tag": tag,
            "module": mod_path,
            "rec_fixed": round(r_fix, 4),
            "rec_zeroshot_jit3": round(r_zs_jit3, 4),
            "rec_train_jit4": round(r_tr_jit4, 4),
            "rec_ood_jit7": round(r_tr_jit7, 4),
            "cod_train_jit3": round(c_jit3, 4),
            "cod_ood_jit6": round(c_jit6, 4),
            "steps": {"fix": st_fix, "jit_rec": st_jit, "jit_cod": st_cod},
        }
        results.append(row)
        print(
            f"[Test1-Jitter] {tag:22s} | RecFix={r_fix:.3f} -> ZS-Jit3={r_zs_jit3:.3f} | "
            f"TrJit4={r_tr_jit4:.3f} -> OOD-Jit7={r_tr_jit7:.3f} | "
            f"CodJit3={c_jit3:.3f} -> OOD-Jit6={c_jit6:.3f}"
        )

    out = Path("rung1/test1_jitter_results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    default_models = [
        ("nexus2_v3", "islands.gen2_nexus.nexus2"),
        ("island_b_ctm", "islands.island_b_adaptive_ctm.model"),
        ("island_d_pred", "islands.island_d_active_pred.model"),
        ("island_c_dasm", "islands.island_c_neurosym_os.model"),
        ("transformer_2026", "rung1.baselines_2026.transformer_nope_lora"),
        ("gated_deltanet_2026", "rung1.baselines_2026.gated_deltanet"),
    ]
    run_test1_jitter(default_models, budget_s=10.0)
