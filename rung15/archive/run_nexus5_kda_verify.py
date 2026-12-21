"""Verify & Race NEXUS-5-KDA on the EXACT 2026 SOTA Architecture Showdown protocol."""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path

import torch

from bench.protocol import ArchConfig
from bench.run_eval import verify_anti_cheat
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test3_real_python import _bug_cases_to_tensors, _build_real_py_bug_cases, _eval_exec_bug_fixes
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.archive.nexus5_lab.nexus5_kda import NEXUS5KDA
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic
from rung15.archive.test_sota_architectures import OUT_PATH, _measure_state_kb_1024


def verify_nexus5_kda() -> None:
    cfg_cpu = ArchConfig(vocab_size=128, d_model=64, max_params=500_000, seed=42, extra={"n_layers": 4, "n_heads": 4, "d_k": 16, "d_v": 16})
    ac = verify_anti_cheat(lambda: NEXUS5KDA(cfg_cpu), torch.device("cpu"))
    assert ac["anti_cheat_passed"], f"CPU anti-cheat failed: {ac}"
    print(f"[CPU anti-cheat NEXUS-5-KDA] PASS | causal={ac['causal_max_diff']:.2e} | step_diff={ac['step_seq_max_diff']:.2e}")

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=42, extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "kda_chunk_size": 16})
    m = NEXUS5KDA(cfg).to(dev)
    m.eval()
    toks = torch.randint(1, 4096, (2, 40), device=dev)
    with torch.no_grad():
        lg_seq, _, _ = m.forward_sequence(toks)
        st = m.init_state(2, dev)
        outs = []
        for t in range(40):
            lt, st, _ = m.step(toks[:, t], st)
            outs.append(lt)
        diff = (lg_seq - torch.stack(outs, dim=1)).abs().max().item()
    assert diff < 1e-4, f"MPS step/seq mismatch: {diff}"

    # Verify bf16 autocast finite forward+backward
    m.train()
    x = torch.randint(1, 4096, (2, 64), device=dev)
    y = torch.randint(1, 4096, (2, 64), device=dev)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16):
        lg, _, _ = m.forward_sequence(x)
        loss = torch.nn.functional.cross_entropy(lg.float().reshape(-1, 4096), y.reshape(-1))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    print(f"[MPS + bf16 NEXUS-5-KDA] PASS | params={m.count_parameters():,} | step_diff={diff:.2e} | bf16_loss={loss.item():.4f}")


def main(lm_steps: int = 1000, eval_every: int = 250, bug_steps: int = 220, seed: int = 42):
    verify_nexus5_kda()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)

    bs, L = 32, 128
    n_slots = (tr_stream.size(0) - L - 2) // L
    rng_s = random.Random(seed + 909)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _lm_batch(step_i: int):
        base = step_i * bs
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L : slot_order[(base + j) % n_slots] * L + L] for j in range(bs)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L + 1 : slot_order[(base + j) % n_slots] * L + L + 1] for j in range(bs)]
        return torch.stack(xs), torch.stack(ys)

    bug_tr = _bug_cases_to_tensors(_build_real_py_bug_cases(tok, 700, seed=seed + 10))
    bug_ev = _build_real_py_bug_cases(tok, 140, seed=seed + 11)

    cfg = ArchConfig(
        vocab_size=4096,
        d_model=128,
        max_params=3_000_000,
        seed=seed,
        extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "kda_chunk_size": 16, "use_v_resid": True, "use_novelty": True, "name": "NEXUS-5-KDA (3:1)"},
    )

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    torch.manual_seed(seed)
    m = NEXUS5KDA(cfg).to(device)
    params = m.count_parameters()
    state_kb_1024 = _measure_state_kb_1024(m, device)
    opt = MuonAdamW(m, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)

    ones_mask = torch.ones((bs, L), device=device)
    warmup = max(25, lm_steps // 20)
    curve = []
    max_gn = 0.0
    train_wall = 0.0
    print(f"\n=== [NEXUS-5-KDA (3:1)] params={params:,} | state@1024={state_kb_1024:.1f} KB | {lm_steps} steps ({lm_steps*bs*L/1e6:.2f}M tok, Muon+AdamW) ===")

    for si in range(1, lm_steps + 1):
        m.train()
        scale = (si / warmup) if si <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - warmup) / (lm_steps - warmup))))
        opt.set_lr_scale(scale)
        xb, yb = _lm_batch(si - 1)
        t0 = time.perf_counter()
        lv, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones_mask, opt)
        if device.type == "mps" and (si % eval_every == 0 or si == lm_steps):
            torch.mps.synchronize()
        train_wall += time.perf_counter() - t0
        max_gn = max(max_gn, gn)
        assert math.isfinite(lv), f"NaN/Inf at step {si}"

        if si % eval_every == 0 or si == lm_steps:
            b128, _ = _eval_val_bpb(m, va_stream, 128, bpt, device, n_seqs=32, bs=8)
            b384, _ = _eval_val_bpb(m, va_stream, 384, bpt, device, n_seqs=16, bs=4)
            curve.append({"step": si, "wall_s": round(train_wall, 1), "bpb_128": round(b128, 4), "bpb_384": round(b384, 4)})
            print(f"  step {si:4d} ({train_wall:5.1f}s) | bpb128={b128:.4f} | bpb384={b384:.4f} | max_gn={max_gn:.2f}")

    b1024, _ = _eval_val_bpb(m, va_stream, 1024, bpt, device, n_seqs=8, bs=2)
    del m, opt
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    torch.manual_seed(seed + 200)
    rng_b = random.Random(seed + 201)
    m_b = NEXUS5KDA(cfg).to(device)
    opt_b = MuonAdamW(m_b, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)
    m_b.train()
    for _ in range(bug_steps):
        idx = torch.tensor(rng_b.sample(range(bug_tr[0].size(0)), 16), dtype=torch.long)
        _train_step_generic(m_b, bug_tr[0][idx].to(device), bug_tr[1][idx].to(device), bug_tr[2][idx].to(device), opt_b)
    if device.type == "mps":
        torch.mps.synchronize()
    bug_pass = _eval_exec_bug_fixes(m_b, tok, bug_ev, device)
    del m_b, opt_b

    row = {
        "label": "NEXUS-5-KDA (3:1)",
        "params": params,
        "bpb_128": curve[-1]["bpb_128"],
        "bpb_384": curve[-1]["bpb_384"],
        "bpb_1024": round(b1024, 4),
        "bugfix_exec_220st": round(bug_pass, 4),
        "state_kb_1024": state_kb_1024,
        "train_wall_s": round(train_wall, 1),
        "tok_per_s": round((lm_steps * bs * L) / max(train_wall, 1e-3), 1),
        "max_grad_norm": round(max_gn, 2),
        "curve": curve,
    }
    print(
        f"  [DONE NEXUS-5-KDA (3:1)] bpb(128/384/1024)={row['bpb_128']:.4f}/{row['bpb_384']:.4f}/{row['bpb_1024']:.4f} | "
        f"BugFix={bug_pass:.3f} | state@1024={state_kb_1024:.1f} KB | {row['tok_per_s']:.0f} tok/s | max_gn={max_gn:.2f}"
    )

    payload = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {"results": []}
    payload["results"] = [r for r in payload.get("results", []) if r["label"] != "NEXUS-5-KDA (3:1)"] + [row]
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
