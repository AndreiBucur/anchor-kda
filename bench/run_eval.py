"""Immutable 4-pillar evaluator & anti-cheat verifier (`bench/run_eval.py`)."""

from __future__ import annotations

import importlib
import json
import time
from typing import Any, Callable

import torch

from bench.profiler import profile_model_efficiency
from bench.protocol import ArchConfig, BaseArchitecture
from bench.tasks.coding_exec import run_coding_pillar
from bench.tasks.computer_sim import run_computer_use_pillar
from bench.tasks.memory_stress import run_memory_pillar
from bench.vocab import VOCAB_SIZE


def load_model_factory(module_path: str, cfg: ArchConfig | None = None) -> Callable[[], BaseArchitecture]:
    """Dynamically import a model module exposing `create_model(cfg: ArchConfig)`."""
    mod = importlib.import_module(module_path)
    if not hasattr(mod, "create_model"):
        raise ValueError(f"Module {module_path} must expose create_model(cfg: ArchConfig) -> BaseArchitecture")
    base_cfg = cfg or ArchConfig()

    def _factory() -> BaseArchitecture:
        return mod.create_model(base_cfg)

    return _factory


def verify_anti_cheat(
    factory: Callable[[], BaseArchitecture],
    device: torch.device,
    max_params: int = 500_000,
) -> dict[str, Any]:
    """Enforce strict scientific validity before benchmarking:
    1. Parameter budget compliance (`params <= max_params`)
    2. Strict causality check (mutating tokens at t > k CANNOT change logits at t <= k)
    3. Consistency between `step()` and `forward_sequence()`
    """
    torch.manual_seed(1234)
    model = factory().to(device)
    model.eval()

    params = model.count_parameters()
    if params > max_params:
        raise ValueError(f"Parameter budget exceeded: {params} > {max_params}")

    rng = torch.Generator(device="cpu").manual_seed(777)
    x1 = torch.randint(1, VOCAB_SIZE, (2, 16), generator=rng, device=device)
    x2 = x1.clone()
    x2[:, 8:] = torch.randint(1, VOCAB_SIZE, (2, 8), generator=rng, device=device)

    with torch.no_grad():
        y1, _, _ = model.forward_sequence(x1)
        y2, _, _ = model.forward_sequence(x2)
        causal_diff = float((y1[:, :8] - y2[:, :8]).abs().max().item())
        if causal_diff > 1e-4:
            raise ValueError(f"CAUSALITY VIOLATION! Future tokens leaked into past logits (diff={causal_diff:.6f})")

        # Verify step-by-step matches forward_sequence
        st = model.init_state(2, device)
        step_outs = []
        for t in range(16):
            lt, st, _ = model.step(x1[:, t], st)
            step_outs.append(lt)
        y_step = torch.stack(step_outs, dim=1)
        step_diff = float((y1 - y_step).abs().max().item())
        if step_diff > 1e-3:
            raise ValueError(
                f"STEP/SEQUENCE MISMATCH! forward_sequence() differs from step() by {step_diff:.6f}"
            )

    return {
        "anti_cheat_passed": True,
        "params": params,
        "causal_max_diff": round(causal_diff, 7),
        "step_seq_max_diff": round(step_diff, 7),
        "model_name": model.name,
        "paradigm": model.paradigm,
    }


def evaluate_architecture(
    module_path: str,
    seed: int = 42,
    train_budget_s: float = 14.0,
    sealed: bool = False,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Run the full locked 4-pillar gauntlet and return a complete structured report."""
    device = torch.device(device_str)
    cfg = ArchConfig(seed=seed)
    factory = load_model_factory(module_path, cfg)

    t_total_start = time.perf_counter()
    checks = verify_anti_cheat(factory, device=device, max_params=cfg.max_params)

    coding = run_coding_pillar(factory, device=device, train_budget_s=train_budget_s, seed=seed, sealed=sealed)
    comp_use = run_computer_use_pillar(factory, device=device, train_budget_s=train_budget_s * 0.85, seed=seed, sealed=sealed)
    memory = run_memory_pillar(factory, device=device, train_budget_s=train_budget_s, seed=seed, sealed=sealed)
    eff = profile_model_efficiency(factory, device=device, short_len=64, long_len=1024)

    # Sample efficiency combines 20%-data accuracy across coding & memory
    sample_eff = 0.5 * coding["coding_sample_eff_20pct"] + 0.5 * memory["memory_sample_eff_20pct"]
    efficiency_score = (
        0.30 * sample_eff
        + 0.30 * eff["horizon_scaling_score"]
        + 0.20 * eff["speed_score"]
        + 0.20 * eff["compactness_score"]
    )

    overall_score = (
        0.25 * coding["coding_score"]
        + 0.25 * comp_use["computer_use_score"]
        + 0.25 * memory["memory_score"]
        + 0.25 * efficiency_score
    )

    total_wall = time.perf_counter() - t_total_start

    return {
        "module": module_path,
        "model_name": checks["model_name"],
        "paradigm": checks["paradigm"],
        "seed": seed,
        "sealed": sealed,
        "train_budget_s": train_budget_s,
        "total_wall_s": round(total_wall, 2),
        "overall_score": round(overall_score, 4),
        "pillars": {
            "coding": coding["coding_score"],
            "computer_use": comp_use["computer_use_score"],
            "memory": memory["memory_score"],
            "efficiency": round(efficiency_score, 4),
        },
        "checks": checks,
        "coding_details": coding,
        "computer_use_details": comp_use,
        "memory_details": memory,
        "efficiency_details": {
            **eff,
            "sample_efficiency_20pct": round(sample_eff, 4),
            "efficiency_score": round(efficiency_score, 4),
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=float, default=14.0)
    parser.add_argument("--sealed", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    res = evaluate_architecture(
        args.module,
        seed=args.seed,
        train_budget_s=args.budget,
        sealed=args.sealed,
        device_str=args.device,
    )
    print(json.dumps(res, indent=2))
