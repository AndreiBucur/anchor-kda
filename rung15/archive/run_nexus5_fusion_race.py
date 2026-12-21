"""Verify & Race NEXUS-5 Fusion candidates (`5F1`, `5F2`) on the EXACT NEXUS-5 Arena protocol."""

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
from rung15.archive.nexus5_lab.nexus5_fusion import NEXUS5Fusion
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

OUT_PATH = Path("rung15/nexus5_arena_results.json")


def verify_fusion_models() -> None:
    for use_nov in (False, True):
        cfg_cpu = ArchConfig(vocab_size=128, d_model=64, max_params=500_000, seed=42, extra={"n_layers": 4, "n_heads": 4, "d_k": 16, "d_v": 16, "use_novelty": use_nov})
        ac = verify_anti_cheat(lambda cfg=cfg_cpu: NEXUS5Fusion(cfg), torch.device("cpu"))
        assert ac["anti_cheat_passed"], f"Anti-cheat failed for use_nov={use_nov}: {ac}"
        print(f"[verify CPU nov={use_nov}] PASS | causal={ac['causal_max_diff']:.2e} | step_diff={ac['step_seq_max_diff']:.2e}")

        if torch.backends.mps.is_available():
            dev = torch.device("mps")
            cfg_mps = ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=42, extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "use_novelty": use_nov})
            m = NEXUS5Fusion(cfg_mps).to(dev).eval()
            toks = torch.randint(0, 4096, (2, 24), device=dev)
            with torch.no_grad():
                lg_seq, _, _ = m.forward_sequence(toks, state=None)
                st = m.init_state(2, dev)
                outs = []
                for t in range(24):
                    lt, st, _ = m.step(toks[:, t], st)
                    outs.append(lt)
                lg_step = torch.stack(outs, dim=1)
                diff = (lg_seq - lg_step).abs().max().item()
            assert diff < 1e-4, f"MPS step/seq mismatch: {diff}"
            print(f"[verify MPS nov={use_nov}] PASS | params={m.count_parameters():,} | step_diff={diff:.2e}")


def run_fusion_race(lm_steps: int = 1000, eval_every: int = 250, bug_steps: int = 220, seed: int = 42):
    verify_fusion_models()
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

    existing = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else []
    existing = [r for r in existing if not r["label"].startswith("NEXUS-5F")]

    entrants = [
        ("NEXUS-5F1 (VRes+DualK+QLatch)", False),
        ("NEXUS-5F2 (VRes+DualK+Q+BNov)", True),
    ]

    ones_mask = torch.ones((bs, L), device=device)
    warmup = max(25, lm_steps // 20)

    for label, use_nov in entrants:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        cfg = ArchConfig(
            vocab_size=4096,
            d_model=128,
            max_params=3_000_000,
            seed=seed,
            extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32, "use_novelty": use_nov, "name": label},
        )
        torch.manual_seed(seed)
        m = NEXUS5Fusion(cfg).to(device)
        params = m.count_parameters()
        opt = MuonAdamW(m, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)

        curve = []
        max_gn = 0.0
        train_wall = 0.0
        print(f"\n=== [{label}] params={params:,} | {lm_steps} steps ({lm_steps*bs*L/1e6:.2f}M tok, Muon+AdamW) ===")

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
            assert math.isfinite(lv), f"NaN/Inf at step {si} for {label}"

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
        m_b = NEXUS5Fusion(cfg).to(device)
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
            "label": label,
            "params": params,
            "bpb_128": curve[-1]["bpb_128"],
            "bpb_384": curve[-1]["bpb_384"],
            "bpb_1024": round(b1024, 4),
            "bugfix_exec_220st": round(bug_pass, 4),
            "train_wall_s": round(train_wall, 1),
            "tok_per_s": round((lm_steps * bs * L) / max(train_wall, 1e-3), 1),
            "max_grad_norm": round(max_gn, 2),
            "curve": curve,
        }
        existing.append(row)
        print(
            f"  [DONE {label}] bpb(128/384/1024)={row['bpb_128']:.4f}/{row['bpb_384']:.4f}/{row['bpb_1024']:.4f} | "
            f"BugFix={bug_pass:.3f} | {row['tok_per_s']:.0f} tok/s ({train_wall:.1f}s)"
        )
        OUT_PATH.write_text(json.dumps(existing, indent=2) + "\n")


if __name__ == "__main__":
    run_fusion_race()
