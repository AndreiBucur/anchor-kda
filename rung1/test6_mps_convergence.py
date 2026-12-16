"""Rung 1.5 (Test 6): The 'Bitter Lesson' Late-Training Crossover Test on Apple M1 MPS GPU.

Answers the decisive pre-GPU question:
  If we train for 2,000 steps (~8.2M UNIQUE real Python tokens, strict package-level
  train/val split, 1-epoch streaming — zero memorization!) with warmup + cosine LR on M1 MPS,
  does `Transformer-2026` or an exact apples-to-apples `Gated-DeltaNet-Hybrid (3:1)` catch up
  and cross underneath `NEXUS-4-Hybrid (3:1)`, or does `NEXUS-4-Hybrid` hold/widen its lead?

Also runs an Equal-Step `exec()`-verified Real Python Bug-Fixing benchmark on MPS (removing
Test 3's 2.5x CPU step asymmetry) + long-context 8x extrapolation (`L = 1,024`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sysconfig
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from bench.profiler import _estimate_state_bytes
from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test3_real_python import _bug_cases_to_tensors, _build_real_py_bug_cases, _eval_exec_bug_fixes
from rung1.test5_chunkwise_scaling import estimate_step_flops
from rung15.models import create_gdn_hybrid, create_nexus4_hybrid

CORPUS_CACHE = Path("rung1/cache/real_py_12m_4096.pt")
RESULTS_PATH = Path("rung1/test6_mps_convergence_results.json")


def build_or_load_expanded_python_corpus(
    tok: FastByteBPE,
    target_train_toks: int = 10_000_000,
    target_val_toks: int = 800_000,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Build a ~10M-token real Python stdlib+site-packages corpus with STRICT package-level split."""
    if CORPUS_CACHE.exists():
        d = torch.load(CORPUS_CACHE, weights_only=True)
        return d["train"].long(), d["val"].long(), float(d["bytes_per_tok"])

    stdlib = Path(sysconfig.get_paths()["stdlib"])
    purelib = Path(sysconfig.get_paths()["purelib"])
    all_files: list[tuple[str, Path]] = []
    seen_real: set[Path] = set()
    for root_tag, root in [("stdlib", stdlib), ("site", purelib)]:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.py")):
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp in seen_real:
                continue
            sz = p.stat().st_size
            if 1_500 <= sz <= 60_000:
                seen_real.add(rp)
                rel = p.relative_to(root)
                pkg = f"{root_tag}:{rel.parts[0]}"
                all_files.append((pkg, p))

    # Deterministic shuffled order (so corpus spans diverse libraries, not just one package)
    rng = random.Random(2026)
    rng.shuffle(all_files)

    tr_ids: list[int] = []
    va_ids: list[int] = []
    va_bytes = 0
    tr_files_used = 0
    va_files_used = 0

    for pkg, p in all_files:
        # Strict package-level holdout: 10% of packages reserved exclusively for validation!
        h = int(hashlib.md5(pkg.encode()).hexdigest()[:8], 16) % 10
        is_val = h == 0
        if is_val and len(va_ids) >= target_val_toks:
            continue
        if (not is_val) and len(tr_ids) >= target_train_toks:
            if len(va_ids) >= target_val_toks:
                break
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 500:
            continue
        ids = tok.encode(txt)
        if not ids:
            continue
        if is_val:
            va_bytes += len(txt.encode("utf-8"))
            va_ids.append(tok.bos_id)
            va_ids.extend(ids)
            va_files_used += 1
        else:
            tr_ids.append(tok.bos_id)
            tr_ids.extend(ids)
            tr_files_used += 1

    bpt = va_bytes / max(len(va_ids), 1)
    tr_t = torch.tensor(tr_ids, dtype=torch.int16)
    va_t = torch.tensor(va_ids, dtype=torch.int16)
    CORPUS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": tr_t, "val": va_t, "bytes_per_tok": bpt}, CORPUS_CACHE)
    print(
        f"[Test6-Corpus] Built & cached {tr_files_used} train files ({tr_t.numel():,} toks) | "
        f"{va_files_used} held-out pkg files ({va_t.numel():,} toks) | bytes/tok={bpt:.2f}"
    )
    return tr_t.long(), va_t.long(), bpt


def _check_mps_parity(name: str, factory: Callable[[], BaseArchitecture], device: torch.device) -> float:
    torch.manual_seed(123)
    m = factory().to(device)
    m.eval()
    x = torch.randint(1, 4096, (2, 16), device=device)
    with torch.no_grad():
        y_seq, _, _ = m.forward_sequence(x)
        st = m.init_state(2, device)
        outs = []
        for t in range(16):
            lt, st, _ = m.step(x[:, t], st)
            outs.append(lt)
        y_step = torch.stack(outs, dim=1)
        diff = float((y_seq - y_step).abs().max().item())
        assert torch.isfinite(y_seq).all(), f"Non-finite logits on {device} for {name}"
        assert diff < 1e-3, f"MPS step/seq mismatch for {name}: {diff}"
    del m
    if device.type == "mps":
        torch.mps.empty_cache()
    return diff


def _eval_val_bpb(
    model: BaseArchitecture,
    va_stream: torch.Tensor,
    seq_len: int,
    bpt: float,
    device: torch.device,
    n_seqs: int = 32,
    bs: int = 8,
) -> tuple[float, int]:
    model.eval()
    max_s = va_stream.size(0) - seq_len - 2
    stride = max(1, max_s // n_seqs)
    total_nll = 0.0
    total_toks = 0
    state_bytes = 0
    with torch.no_grad():
        for i in range(0, n_seqs, bs):
            cur_bs = min(bs, n_seqs - i)
            xs = [va_stream[((i + j) * stride) % max_s : ((i + j) * stride) % max_s + seq_len] for j in range(cur_bs)]
            ys = [va_stream[((i + j) * stride) % max_s + 1 : ((i + j) * stride) % max_s + seq_len + 1] for j in range(cur_bs)]
            xb = torch.stack(xs).to(device)
            yb = torch.stack(ys).to(device)
            lg, st, _ = model.forward_sequence(xb)
            if i == 0:
                state_bytes = _estimate_state_bytes(st) // cur_bs
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            total_toks += xb.numel()
    bpb = ((total_nll / max(total_toks, 1)) / math.log(2.0)) / bpt
    return bpb, state_bytes


def run_test6(
    n_steps: int = 2000,
    bs: int = 32,
    seq_len: int = 128,
    eval_every: int = 250,
    bug_steps: int = 220,
    seed: int = 42,
    device_str: str = "mps",
) -> dict:
    device = torch.device(device_str if (device_str != "mps" or torch.backends.mps.is_available()) else "cpu")
    tok = FastByteBPE.train_or_load(vocab_size=4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)
    print(
        f"[Test6-MPS] Device={device} | steps={n_steps} x BS={bs} x L={seq_len} = {n_steps*bs*seq_len:,} tokens | "
        f"train_pool={tr_stream.numel():,} | val_pool={va_stream.numel():,}"
    )

    # Identical deterministic non-overlapping 1-epoch streaming batch indices across all 3 models!
    n_slots = (tr_stream.size(0) - seq_len - 2) // seq_len
    rng = random.Random(seed + 909)
    slot_order = list(range(n_slots))
    rng.shuffle(slot_order)

    def _get_batch(step_i: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        base = step_i * bs
        for j in range(bs):
            s = slot_order[(base + j) % n_slots] * seq_len
            xs.append(tr_stream[s : s + seq_len])
            ys.append(tr_stream[s + 1 : s + seq_len + 1])
        return torch.stack(xs), torch.stack(ys)

    # Pre-build Equal-Step Real Python Bug-Fix datasets (4K BPE)
    bug_tr_cases = _build_real_py_bug_cases(tok, n_samples=700, seed=seed + 10)
    bug_ev_cases = _build_real_py_bug_cases(tok, n_samples=140, seed=seed + 11)
    bug_tr = _bug_cases_to_tensors(bug_tr_cases)

    # Exact matched ~1.35M param 3:1 specs on vocab=4,096
    cfg = lambda extra: ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=seed, extra=extra)
    specs: list[tuple[str, Callable[[], BaseArchitecture]]] = [
        ("Transformer-2026 (NoPE)", lambda: mk_tf(cfg({"n_layers": 4, "n_heads": 4}))),
        ("GDN-Hybrid-2026 (3:1)", lambda: create_gdn_hybrid(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
        ("NEXUS-4-Hybrid (3:1)", lambda: create_nexus4_hybrid(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
    ]

    all_results: dict = {
        "config": {
            "device": str(device),
            "n_steps": n_steps,
            "batch_size": bs,
            "seq_len": seq_len,
            "total_tokens": n_steps * bs * seq_len,
            "eval_every": eval_every,
            "bug_steps": bug_steps,
            "seed": seed,
            "train_corpus_tokens": int(tr_stream.numel()),
            "val_corpus_tokens": int(va_stream.numel()),
        },
        "models": [],
    }

    max_lr = 3.5e-3
    min_lr = 2.0e-4
    warmup = max(20, n_steps // 20)
    ones_mask = torch.ones((bs, seq_len), device=device)

    for name, factory in specs:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        parity_diff = _check_mps_parity(name, factory, device)
        torch.manual_seed(seed)
        model = factory().to(device)
        params = model.count_parameters()
        step_flops = estimate_step_flops(model, bs, seq_len)
        opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=1e-2, betas=(0.9, 0.95))

        print(f"\n=== [{name}] params={params:,} | mps_parity={parity_diff:.1e} | starting {n_steps} steps ===")
        curve = []
        t_start = time.perf_counter()
        train_wall_only = 0.0

        for step_i in range(1, n_steps + 1):
            model.train()
            if step_i <= warmup:
                lr = max_lr * step_i / warmup
            else:
                prog = (step_i - warmup) / max(1, n_steps - warmup)
                lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            xb, yb = _get_batch(step_i - 1)
            t_s0 = time.perf_counter()
            loss_val = model.train_batch(xb.to(device), yb.to(device), ones_mask, opt)
            if device.type == "mps" and (step_i % eval_every == 0 or step_i == n_steps):
                torch.mps.synchronize()
            train_wall_only += time.perf_counter() - t_s0
            assert math.isfinite(loss_val), f"NaN/Inf loss at step {step_i} for {name}"

            if step_i % eval_every == 0 or step_i == n_steps:
                bpb_128, _ = _eval_val_bpb(model, va_stream, 128, bpt, device, n_seqs=32, bs=8)
                bpb_384, _ = _eval_val_bpb(model, va_stream, 384, bpt, device, n_seqs=16, bs=4)
                toks_seen = step_i * bs * seq_len
                gflops = step_flops * step_i / 1e9
                pt = {
                    "step": step_i,
                    "tokens": toks_seen,
                    "gflops": round(gflops, 2),
                    "wall_s": round(train_wall_only, 1),
                    "train_loss": round(loss_val, 4),
                    "val_bpb_128": round(bpb_128, 4),
                    "val_bpb_384": round(bpb_384, 4),
                }
                curve.append(pt)
                print(
                    f"  step {step_i:4d}/{n_steps} | tok={toks_seen/1e6:5.2f}M | {gflops:7.1f} GF | "
                    f"{train_wall_only:5.1f}s ({toks_seen/max(train_wall_only,1e-3):6.0f} tok/s) | "
                    f"bpb128={bpb_128:.4f} | bpb384={bpb_384:.4f}"
                )

        # Final 8x long-context check (L=1,024) + state bytes
        bpb_1024, state_1024 = _eval_val_bpb(model, va_stream, 1024, bpt, device, n_seqs=8, bs=2)
        del model, opt
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # Equal-Step Real Python exec() Bug-Fix benchmark on MPS (removes Test 3 step asymmetry!)
        torch.manual_seed(seed + 200)
        rng_b = random.Random(seed + 201)
        m_bug = factory().to(device)
        opt_b = torch.optim.AdamW(m_bug.parameters(), lr=3.5e-3, weight_decay=1e-2)
        m_bug.train()
        t_b0 = time.perf_counter()
        for _ in range(bug_steps):
            idx = torch.tensor(rng_b.sample(range(bug_tr[0].size(0)), 16), dtype=torch.long)
            m_bug.train_batch(bug_tr[0][idx].to(device), bug_tr[1][idx].to(device), bug_tr[2][idx].to(device), opt_b)
        if device.type == "mps":
            torch.mps.synchronize()
        bug_wall = time.perf_counter() - t_b0
        bug_pass = _eval_exec_bug_fixes(m_bug, tok, bug_ev_cases, device)
        del m_bug, opt_b
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        print(
            f"  [DONE {name}] final bpb128={curve[-1]['val_bpb_128']:.4f} | bpb384={curve[-1]['val_bpb_384']:.4f} | "
            f"bpb1024={bpb_1024:.4f} (State@1024={state_1024/1024:.1f}KB) | "
            f"EqualStep({bug_steps}) PyBugFix(exec)={bug_pass:.3f} ({bug_wall:.1f}s)"
        )

        all_results["models"].append(
            {
                "name": name,
                "params": params,
                "mps_parity_diff": round(parity_diff, 7),
                "curve": curve,
                "final_bpb_128": curve[-1]["val_bpb_128"],
                "final_bpb_384": curve[-1]["val_bpb_384"],
                "final_bpb_1024": round(bpb_1024, 4),
                "state_kb_at_1024": round(state_1024 / 1024.0, 2),
                "train_wall_s": round(train_wall_only, 1),
                "avg_tok_per_s": round((n_steps * bs * seq_len) / max(train_wall_only, 1e-3), 1),
                "equal_step_bugfix_exec": round(bug_pass, 4),
                "bugfix_wall_s": round(bug_wall, 1),
            }
        )
        # Incremental save after every model
        RESULTS_PATH.write_text(json.dumps(all_results, indent=2) + "\n")

    # Compute explicit Early vs Mid vs Final Crossover Gap Summary!
    by_name = {m["name"]: m for m in all_results["models"]}
    if len(by_name) == 3:
        tf = by_name["Transformer-2026 (NoPE)"]["curve"]
        gd = by_name["GDN-Hybrid-2026 (3:1)"]["curve"]
        nx = by_name["NEXUS-4-Hybrid (3:1)"]["curve"]
        summary = []
        for pt_t, pt_g, pt_n in zip(tf, gd, nx):
            summary.append(
                {
                    "step": pt_n["step"],
                    "tokens_M": round(pt_n["tokens"] / 1e6, 2),
                    "nexus_minus_tf_128": round(pt_n["val_bpb_128"] - pt_t["val_bpb_128"], 4),
                    "nexus_minus_gdn_128": round(pt_n["val_bpb_128"] - pt_g["val_bpb_128"], 4),
                    "nexus_minus_tf_384": round(pt_n["val_bpb_384"] - pt_t["val_bpb_384"], 4),
                    "nexus_minus_gdn_384": round(pt_n["val_bpb_384"] - pt_g["val_bpb_384"], 4),
                }
            )
        all_results["crossover_gaps"] = summary
        RESULTS_PATH.write_text(json.dumps(all_results, indent=2) + "\n")
        print("\n=== CROSSOVER GAP SUMMARY (negative = NEXUS-4-Hybrid WINS) ===")
        for s in summary:
            print(
                f"  step={s['step']:4d} ({s['tokens_M']:4.2f}M tok) | "
                f"vs TF(128)={s['nexus_minus_tf_128']:+.4f} vs GDN(128)={s['nexus_minus_gdn_128']:+.4f} | "
                f"vs TF(384)={s['nexus_minus_tf_384']:+.4f} vs GDN(384)={s['nexus_minus_gdn_384']:+.4f}"
            )

    return all_results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--bug-steps", type=int, default=220)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    run_test6(
        n_steps=args.steps,
        bs=args.bs,
        seq_len=args.seq_len,
        eval_every=args.eval_every,
        bug_steps=args.bug_steps,
        device_str=args.device,
    )
