"""Pillar 3: True Memory Stress Suite.

Exposes the 3 fatal memory bottlenecks of standard LLMs & JEPAs:
  3A. Long-Horizon Overwrite Associative Recall + 4x/16x Length Extrapolation
      (Train at L=64 -> test at L=64, L=256, L=1024; requires exact overwrite & ancient recall!)
  3B. Online Continual Learning & Zero Catastrophic Forgetting
      (Train on Rule Family A -> stream ONLY Rule Family B via online_update, ZERO replay
       -> measure harmonic mean of A retention & B mastery!)
  3C. Test-Time Procedural Skill Consolidation (Few-Shot Online Mastery)
      (Brand-new unseen key->action rule table at test time across 5 sequential episodes
       with immediate feedback -> measure Ep5 mastery & Ep5-Ep1 adaptation gain!)
"""

from __future__ import annotations

import random
import time
from typing import Callable

import torch

from bench.protocol import BaseArchitecture, detach_state
from bench.vocab import (
    BOS,
    FEEDBACK,
    PAD,
    QUERY,
    SEP,
    key_tok,
    op_tok,
    sym_tok,
    val_tok,
)

OP_BIND = op_tok(28)  # [OP_BIND, key, val]


def build_overwrite_recall_dataset(
    n_samples: int,
    seq_len: int,
    n_keys: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate long-horizon associative overwrite recall sequences.

    Stream mixes `[OP_BIND, key, val]` updates with distractor symbols `sym_tok(...)`.
    Keys are written, overwritten multiple times, and queried after distractors.
    At least one query tests an ANCIENT untouched key written near the start, and
    another tests a RECENTLY OVERWRITTEN key.
    """
    rng = random.Random(seed)
    tokens = torch.full((n_samples, seq_len), PAD, dtype=torch.long)
    targets = torch.full((n_samples, seq_len), PAD, dtype=torch.long)
    mask = torch.zeros((n_samples, seq_len), dtype=torch.float32)

    for i in range(n_samples):
        store: dict[int, int] = {}
        seq = [BOS]
        tgt = [PAD]
        msk = [0.0]

        # Reserve last 6 slots for final 2 queries (ancient + overwritten)
        body_limit = seq_len - 6
        ancient_key = rng.randrange(n_keys)
        ancient_val = rng.randrange(16)
        store[ancient_key] = ancient_val
        seq.extend([OP_BIND, key_tok(ancient_key), val_tok(ancient_val)])
        tgt.extend([PAD, PAD, PAD])
        msk.extend([0.0, 0.0, 0.0])

        overwritten_keys: list[int] = []
        while len(seq) < body_limit:
            rem = body_limit - len(seq)
            r = rng.random()
            if r < 0.35 and rem >= 3:
                # Bind or overwrite a non-ancient key
                k = rng.randrange(n_keys)
                while k == ancient_key:
                    k = rng.randrange(n_keys)
                v = rng.randrange(16)
                if k in store and store[k] != v:
                    overwritten_keys.append(k)
                store[k] = v
                seq.extend([OP_BIND, key_tok(k), val_tok(v)])
                tgt.extend([PAD, PAD, PAD])
                msk.extend([0.0, 0.0, 0.0])
            elif r < 0.50 and rem >= 2 and len(store) >= 2:
                # Mid-stream query
                qk = rng.choice(list(store.keys()))
                seq.extend([QUERY, key_tok(qk)])
                tgt.extend([PAD, val_tok(store[qk])])
                msk.extend([0.0, 1.0])
            else:
                # Distractor symbol
                seq.append(sym_tok(rng.randrange(20)))
                tgt.append(PAD)
                msk.append(0.0)

        # Pad to body_limit
        while len(seq) < body_limit:
            seq.append(sym_tok(rng.randrange(20)))
            tgt.append(PAD)
            msk.append(0.0)

        # Final query 1: ancient untouched key (tests true long-horizon retention!)
        seq.extend([QUERY, key_tok(ancient_key)])
        tgt.extend([PAD, val_tok(store[ancient_key])])
        msk.extend([0.0, 1.0])

        # Final query 2: overwritten key (tests exact erasure/overwrite!)
        ow_k = rng.choice(overwritten_keys) if overwritten_keys else rng.choice(list(store.keys()))
        seq.extend([QUERY, key_tok(ow_k)])
        tgt.extend([PAD, val_tok(store[ow_k])])
        msk.extend([0.0, 1.0])

        L = min(len(seq), seq_len)
        tokens[i, :L] = torch.tensor(seq[:L], dtype=torch.long)
        targets[i, :L] = torch.tensor(tgt[:L], dtype=torch.long)
        mask[i, :L] = torch.tensor(msk[:L], dtype=torch.float32)

    return tokens, targets, mask


def _eval_masked_acc(
    model: BaseArchitecture,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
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


def _build_rule_family_dataset(
    n_samples: int,
    op_ids: list[int],
    rule_table: dict[int, tuple[int, int]],
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build symbolic rule dataset: [BOS, op_tok(op), key_tok(x), QUERY] -> val_tok((a*x + b) % 16)."""
    rng = random.Random(seed)
    tokens = torch.zeros((n_samples, 4), dtype=torch.long)
    targets = torch.full((n_samples, 4), PAD, dtype=torch.long)
    mask = torch.zeros((n_samples, 4), dtype=torch.float32)
    for i in range(n_samples):
        op = rng.choice(op_ids)
        x = rng.randrange(16)
        a, b = rule_table[op]
        y = (a * x + b) % 16
        tokens[i] = torch.tensor([BOS, op_tok(op), key_tok(x), QUERY], dtype=torch.long)
        targets[i, 3] = val_tok(y)
        mask[i, 3] = 1.0
    return tokens, targets, mask


def _run_continual_learning_test(
    factory: Callable[[], BaseArchitecture],
    device: torch.device,
    train_budget_s: float,
    seed: int,
) -> dict[str, float]:
    """3B: Train on Rule Family A -> adapt ONLY on Rule Family B (no replay) -> measure retention & plasticity."""
    rng = random.Random(seed + 500)
    ops_a = list(range(0, 8))
    ops_b = list(range(8, 16))
    # Distinct affine rules mod 16 (odd multiplier => bijection)
    rule_table = {op: (rng.choice([1, 3, 5, 7, 9, 11]), rng.randrange(16)) for op in ops_a + ops_b}

    tr_a = _build_rule_family_dataset(800, ops_a, rule_table, seed + 501)
    ev_a = _build_rule_family_dataset(200, ops_a, rule_table, seed + 502)
    tr_b = _build_rule_family_dataset(640, ops_b, rule_table, seed + 503)
    ev_b = _build_rule_family_dataset(200, ops_b, rule_table, seed + 504)

    torch.manual_seed(seed + 505)
    model = factory().to(device)
    opt = model.get_optimizer()
    model.train()

    # Phase 1: Learn Rule Family A
    t0 = time.perf_counter()
    batch_size = 32
    while (time.perf_counter() - t0) < train_budget_s:
        idx = torch.tensor(rng.sample(range(tr_a[0].size(0)), batch_size), dtype=torch.long)
        model.train_batch(tr_a[0][idx].to(device), tr_a[1][idx].to(device), tr_a[2][idx].to(device), opt)

    acc_a_before = _eval_masked_acc(model, *ev_a, device=device)

    # Phase 2: Stream ONLY Rule Family B via model.online_update (ZERO replay of A!)
    # Strictly capped at 40 online updates or 3.5 seconds wall-clock.
    t_adapt = time.perf_counter()
    online_state = None
    for step_i in range(40):
        if (time.perf_counter() - t_adapt) > 3.5:
            break
        start = (step_i * 16) % tr_b[0].size(0)
        end = min(start + 16, tr_b[0].size(0))
        xb = tr_b[0][start:end].to(device)
        yb = tr_b[1][start:end].to(device)
        mb = tr_b[2][start:end].to(device)
        online_state = model.online_update(xb, yb, mb, state=online_state, lr=3e-2, steps=1)

    acc_a_after = _eval_masked_acc(model, *ev_a, device=device)
    acc_b_after = _eval_masked_acc(model, *ev_b, device=device)
    hmean = (2.0 * acc_a_after * acc_b_after) / max(acc_a_after + acc_b_after, 1e-8)

    return {
        "continual_a_before": round(acc_a_before, 4),
        "continual_a_after": round(acc_a_after, 4),
        "continual_b_after": round(acc_b_after, 4),
        "continual_forgetting": round(max(0.0, acc_a_before - acc_a_after), 4),
        "continual_hmean": round(hmean, 4),
    }


def _run_test_time_consolidation(
    model: BaseArchitecture,
    device: torch.device,
    seed: int,
    n_trials: int = 16,
) -> dict[str, float]:
    """3C: Test-Time Procedural Skill Consolidation across 5 sequential episodes.

    Uses the trained recall model (frozen slow weights, persistent episode state!)
    to master a brand-new unseen 6-rule mapping over 5 sequential episodes with
    immediate feedback tokens `[QUERY, trigger] -> pred -> [FEEDBACK, true_val]`.
    Models with true persistent fast-weight/associative state jump from random (~6%)
    on Episode 1 to near-100% by Episode 2-5!
    """
    rng = random.Random(seed + 800)
    ep1_hits = 0
    ep5_hits = 0
    total_q = 0

    model.eval()
    with torch.no_grad():
        for _ in range(n_trials):
            # Brand-new unseen 6-entry procedural table
            keys = rng.sample(range(16), 6)
            mapping = {k: rng.randrange(16) for k in keys}
            state = model.init_state(1, device)
            _, state, _ = model.step(torch.tensor([BOS], dtype=torch.long, device=device), state)

            for ep in range(5):
                order = list(keys)
                rng.shuffle(order)
                for k in order:
                    # Query the model for this trigger
                    _, state, _ = model.step(torch.tensor([QUERY], dtype=torch.long, device=device), state)
                    logits, state, _ = model.step(torch.tensor([key_tok(k)], dtype=torch.long, device=device), state)
                    pred = int(logits[0].argmax().item())
                    true_tok = val_tok(mapping[k])
                    if ep == 0:
                        ep1_hits += int(pred == true_tok)
                        total_q += 1
                    elif ep == 4:
                        ep5_hits += int(pred == true_tok)

                    # Provide immediate environment feedback as an explicit binding/feedback trace
                    fb_tensor = torch.tensor([true_tok], dtype=torch.long, device=device)
                    _, state, _ = model.step(torch.tensor([OP_BIND], dtype=torch.long, device=device), state, feedback=fb_tensor)
                    _, state, _ = model.step(torch.tensor([key_tok(k)], dtype=torch.long, device=device), state, feedback=fb_tensor)
                    _, state, _ = model.step(torch.tensor([true_tok], dtype=torch.long, device=device), state, feedback=fb_tensor)
                    state = detach_state(state)

                # Episode separator
                _, state, _ = model.step(torch.tensor([SEP], dtype=torch.long, device=device), state)

    ep1_acc = ep1_hits / max(total_q, 1)
    ep5_acc = ep5_hits / max(total_q, 1)
    return {
        "tta_ep1_acc": round(ep1_acc, 4),
        "tta_ep5_acc": round(ep5_acc, 4),
        "tta_gain": round(ep5_acc - ep1_acc, 4),
    }


def run_memory_pillar(
    factory: Callable[[], BaseArchitecture],
    device: torch.device,
    train_budget_s: float = 14.0,
    seed: int = 42,
    sealed: bool = False,
) -> dict[str, float]:
    """Run all 3 memory stress tests + memory sample efficiency probe."""
    eval_offset = 100_000 if sealed else 0
    long_extrap_len = 1536 if sealed else 1024

    # 3A: Long-horizon overwrite recall (train L=64, test L=64, L=256, L=1024)
    tr_rec = build_overwrite_recall_dataset(1400, seq_len=64, n_keys=16, seed=seed + 201)
    ev_64 = build_overwrite_recall_dataset(160, seq_len=64, n_keys=16, seed=seed + 202 + eval_offset)
    ev_256 = build_overwrite_recall_dataset(96, seq_len=256, n_keys=16, seed=seed + 203 + eval_offset)
    ev_long = build_overwrite_recall_dataset(48, seq_len=long_extrap_len, n_keys=16, seed=seed + 204 + eval_offset)

    torch.manual_seed(seed + 200)
    model = factory().to(device)
    opt = model.get_optimizer()
    model.train()

    batch_size = 32
    rng = random.Random(seed + 210)
    t_start = time.perf_counter()
    step_idx = 0
    rec_budget = train_budget_s * 0.65
    while (time.perf_counter() - t_start) < rec_budget:
        idx = torch.tensor(rng.sample(range(tr_rec[0].size(0)), batch_size), dtype=torch.long)
        model.train_batch(tr_rec[0][idx].to(device), tr_rec[1][idx].to(device), tr_rec[2][idx].to(device), opt)
        step_idx += 1
    rec_wall = time.perf_counter() - t_start

    rec_64 = _eval_masked_acc(model, *ev_64, device=device)
    rec_256 = _eval_masked_acc(model, *ev_256, device=device, batch_size=16)
    rec_long = _eval_masked_acc(model, *ev_long, device=device, batch_size=8)
    recall_long_extrap = 0.20 * rec_64 + 0.35 * rec_256 + 0.45 * rec_long

    # 3C: Test-time procedural skill consolidation using the trained recall model
    tta_metrics = _run_test_time_consolidation(model, device=device, seed=seed + eval_offset)

    # 3B: Continual learning & catastrophic forgetting on fresh copy
    cl_metrics = _run_continual_learning_test(
        factory=factory,
        device=device,
        train_budget_s=max(3.5, train_budget_s * 0.35),
        seed=seed + eval_offset,
    )

    # Sample-efficiency probe on recall (20% data)
    torch.manual_seed(seed + 277)
    low_model = factory().to(device)
    low_opt = low_model.get_optimizer()
    low_model.train()
    n_20 = max(batch_size, tr_rec[0].size(0) // 5)
    t_low = time.perf_counter()
    while (time.perf_counter() - t_low) < max(2.5, rec_budget * 0.35):
        idx = torch.tensor(rng.sample(range(n_20), batch_size), dtype=torch.long)
        low_model.train_batch(tr_rec[0][idx].to(device), tr_rec[1][idx].to(device), tr_rec[2][idx].to(device), low_opt)
    rec_low_data = _eval_masked_acc(low_model, *ev_64, device=device)

    memory_score = (
        0.35 * recall_long_extrap
        + 0.35 * cl_metrics["continual_hmean"]
        + 0.30 * tta_metrics["tta_ep5_acc"]
    )

    return {
        "memory_score": round(memory_score, 4),
        "recall_L64": round(rec_64, 4),
        "recall_L256": round(rec_256, 4),
        "recall_Llong": round(rec_long, 4),
        "recall_long_extrap": round(recall_long_extrap, 4),
        "memory_sample_eff_20pct": round(rec_low_data, 4),
        "memory_train_steps": float(step_idx),
        "memory_train_wall_s": round(rec_wall, 2),
        **cl_metrics,
        **tta_metrics,
    }
