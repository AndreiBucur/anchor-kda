"""Run the Non-Saturated 4-Pillar Hard Eval Suite on ALL FOUR saved 8-Layer (~4.6M) Pretrained Checkpoints.

Evaluates:
  1. Transformer-2026 (8L, 4.33M)   -> rung15/ckpts/tf_8l_4p6m.pt
  2. GDN-Hybrid-2026  (8L, 4.58M)   -> rung15/ckpts/gdn_8l_4p6m.pt
  3. Kimi-KDA-Hybrid  (8L, 4.72M)   -> rung15/ckpts/kda_8l_4p6m.pt
  4. NEXUS-5          (8L, 4.63M)   -> rung15/ckpts/nexus5_8l_4p6m.pt

Merges results cleanly into `rung15/showdown_8l_hard_results.json`.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung15.archive.ablation_nexus42 import NEXUS42Hybrid
from rung15.archive.hard_eval_suite import run_hard_eval_for_model
from rung15.archive.nexus5_lab.nexus5_fusion import NEXUS5Fusion
from rung15.sota_2026_models import KimiKDAHybrid

CKPT_DIR = Path("rung15/ckpts")
OUT_JSON = Path("rung15/showdown_8l_hard_results.json")


def _build_saved_8l(kind: str) -> BaseArchitecture:
    extra = {
        "n_layers": 8,
        "n_heads": 6,
        "d_k": 32,
        "d_v": 32,
        "chunk_size": 32,
        "kda_chunk_size": 16,
        "use_latch": False,
        "use_torus": False,
        "use_v_resid": True,
        "use_novelty": True,
        "name": kind,
    }
    cfg = ArchConfig(vocab_size=4096, d_model=192, max_params=20_000_000, seed=42, extra=extra)
    if kind == "tf":
        return mk_tf(cfg)
    if kind == "gdn":
        return NEXUS42Hybrid(cfg)
    if kind == "kda":
        return KimiKDAHybrid(cfg)
    if kind == "nexus5":
        return NEXUS5Fusion(cfg)
    raise ValueError(f"Unknown kind: {kind}")


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = FastByteBPE.train_or_load(4096)

    payload = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    payload["part_b_hard_eval_suite"] = []

    roster = [
        ("tf", "Transformer-2026 (8L, 4.33M)", CKPT_DIR / "tf_8l_4p6m.pt"),
        ("gdn", "GDN-Hybrid-2026 (8L, 4.58M)", CKPT_DIR / "gdn_8l_4p6m.pt"),
        ("kda", "Kimi-KDA-Hybrid (8L, 4.72M)", CKPT_DIR / "kda_8l_4p6m.pt"),
        ("nexus5", "NEXUS-5 (8L, 4.63M)", CKPT_DIR / "nexus5_8l_4p6m.pt"),
    ]

    for kind, label, ckpt_path in roster:
        assert ckpt_path.exists(), f"Missing {ckpt_path}"
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        m = _build_saved_8l(kind)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        m.load_state_dict(sd)
        m = m.to(device)

        print(f"\n=== [4-Pillar Hard Eval: {label}] ===")
        t0 = time.perf_counter()
        res = run_hard_eval_for_model(m, tok, device, adapt_steps=50, seed=42)
        wall_s = round(time.perf_counter() - t0, 1)
        entry = {"kind": kind, "label": label, "eval_wall_s": wall_s, **res}
        payload["part_b_hard_eval_suite"].append(entry)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

        p1 = res["pillar1_multifile_bugfix"]
        p2 = res["pillar2_hard_terminal"]
        p3 = res["pillar3_repo_niah_overwrite"]
        p4 = res["pillar4_general_noncode"]
        print(
            f"  [DONE {label}] ({wall_s}s)\n"
            f"    P1 MultiFile BugFix (ID 3-4f / OOD 6-8f): {p1['id_3to4_files']['exec_pass_rate']:.3f} / {p1['ood_6to8_files']['exec_pass_rate']:.3f}\n"
            f"    P2 Hard Terminal (4b ID / 6b OOD full | mod-frac): "
            f"{p2['id_4bugs']['full_repo_exec_pass']:.3f} / {p2['ood_6bugs_noisy']['full_repo_exec_pass']:.3f} "
            f"({p2['ood_6bugs_noisy']['avg_modules_passing']:.3f})\n"
            f"    P3 Repo NIAH+OW (K64/K128/K256): {p3['k64']['niah_acc']:.3f} / {p3['k128']['niah_acc']:.3f} / {p3['k256']['niah_acc']:.3f}\n"
            f"    P4 Non-Code Zero-Shot bpb (Eng256/Eng1024/Math256): "
            f"{p4['english_prose_bpb_256']:.4f} / {p4['english_prose_bpb_1024']:.4f} / {p4['math_logic_bpb_256']:.4f}"
        )
        del m
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    print(f"\n[SAVED ALL 4 8L HARD EVALS] -> {OUT_JSON}")


if __name__ == "__main__":
    main()
