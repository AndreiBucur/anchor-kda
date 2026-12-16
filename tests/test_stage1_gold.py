"""Stage 1 ($0 Mac) Gold-Standard Verification Tests (`tests/test_stage1_gold.py`).

Verifies every Stage 1 deliverable before spending GPU dollars on Stage 2 / Stage 3:
  1. Strict causality (0.0 diff) & exact `forward_sequence` vs `step()` parity (<1e-4)
     for `QwenGDNHybrid` (`qwen_gdn`) and `TransformerPP` (`transformer`).
  2. `Qwen-GDN` bf16 + `MuonAdamW` numerical stability (both multi-step small & full 68M 12L).
  3. 68M parameter matching across `kda`, `nexus7_kda`, `qwen_gdn`, and `transformer`
     plus exact KV/state compression verification (`NEXUS-7` vs `TransformerPP`).
  4. `gold_eval.py`: non-overlapping >=262K-token chunk selection across `1K/4K/8K/16K`,
     `val_bpb ± SE`, `paired_bpb_diff`, `NIAH` copy + overwrite (`1K->16K` GPT-2 BPE),
     zero-shot state tracking, and non-destructive `S_3` OOD state-tracking probe.
  5. End-to-end `--dry-run` of Stage 2 (`run_stage2_ablation.py`), Stage 3
     (`run_stage3_chinchilla.py`), and standalone `gold_eval.py` checkpoint loading.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rung15.test_muon_ablation import MuonAdamW
from rung2_gpu.eval_suite import _estimate_state_bytes
from rung2_gpu.gold_eval import (
    build_niah_cases,
    evaluate_bpb_with_se,
    evaluate_inference_scaling,
    evaluate_niah,
    evaluate_state_tracking_probe,
    evaluate_zero_shot_state_tracking,
    paired_bpb_diff,
    score_hellaswag_items,
    score_lambada_items,
    select_nonoverlapping_starts,
)
from rung2_gpu.train_cuda import PRESETS, build_arch


def _small_cfg(vocab: int = 256) -> dict:
    return {
        "vocab_size": vocab,
        "d_model": 64,
        "n_layers": 4,
        "n_heads": 4,
        "d_k": 16,
        "d_v": 16,
        "chunk_size": 16,
    }


@pytest.mark.parametrize("arch", ["qwen_gdn", "anchor_gdn", "transformer"])
def test_peer_models_causality_and_step_parity(arch: str):
    torch.manual_seed(0)
    cfg = _small_cfg()
    model = build_arch(arch, cfg, seed=0, extra_overrides={"kda_chunk_size": 8})
    model.eval()

    x = torch.randint(1, cfg["vocab_size"], (2, 24))
    with torch.no_grad():
        lg_full, _, _ = model.forward_sequence(x, state=None)

        # 1. Strict causality: mutate future tokens [12:] -> logits [:12] MUST be identical
        x_mut = x.clone()
        x_mut[:, 12:] = (x_mut[:, 12:] + 7) % cfg["vocab_size"]
        lg_mut, _, _ = model.forward_sequence(x_mut, state=None)
        causal_diff = float((lg_full[:, :12] - lg_mut[:, :12]).abs().max().item())
        assert causal_diff < 1e-6, f"{arch} leaked future tokens: max_diff={causal_diff}"

        # 2. Exact forward_sequence == repeated step() parity
        st = model.init_state(2, x.device)
        step_lgs = []
        for t in range(x.size(1)):
            lg_t, st, _ = model.step(x[:, t], st)
            step_lgs.append(lg_t)
        lg_step = torch.stack(step_lgs, dim=1)
        parity_err = float((lg_full - lg_step).abs().max().item())
        assert parity_err < 1e-4, f"{arch} step/seq parity error too large: {parity_err}"


@pytest.mark.parametrize("arch", ["qwen_gdn", "anchor_gdn", "transformer", "kda", "nexus7_kda"])
def test_bf16_muon_training_stability_all_four(arch: str):
    """Verify zero NaNs under bf16 autocast + MuonAdamW (specifically targets old Qwen-GDN NaN)."""
    torch.manual_seed(42)
    cfg = _small_cfg(vocab=512)
    ov = {"kda_chunk_size": 16}
    if arch == "nexus7_kda":
        ov.update({"use_householder": True, "use_gated_v0": True, "use_logn_mla": True, "use_novelty": False, "use_x0_skip": False})
    model = build_arch(arch, cfg, seed=42, extra_overrides=ov)
    opt = MuonAdamW(model, muon_lr=1.5e-2, adam_lr=2.0e-3, momentum=0.95, weight_decay=1e-2)

    # Confirm MuonAdamW routes 2D weights to Muon and gates/1D/emb to AdamW
    assert len(opt.muon_params) > 0
    for name, p in model.named_parameters():
        if "gates_proj" in name or "A_log" in name or "dt_bias" in name or "conv" in name or "logn_alpha" in name:
            assert all(p is not mp for mp in opt.muon_params), f"{name} should be routed to AdamW, not Muon!"

    x = torch.randint(1, cfg["vocab_size"], (2, 32))
    y = torch.randint(1, cfg["vocab_size"], (2, 32))
    for step in range(1, 7):
        opt.set_lr_scale(step / 6.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            lg, _, _ = model.forward_sequence(x, state=None)
            loss = F.cross_entropy(lg.float().reshape(-1, cfg["vocab_size"]), y.reshape(-1))
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        assert math.isfinite(float(loss.item())), f"{arch} NaN loss at step {step}"
        assert math.isfinite(gn), f"{arch} NaN grad norm at step {step}"
        for pn, pp in model.named_parameters():
            assert torch.isfinite(pp).all(), f"{arch} non-finite param {pn} at step {step}"


def test_68m_param_matching_kv_compression_and_bf16_step():
    """Verify 68M param matching, KV compression vs TransformerPP, and 68M bf16 forward+backward."""
    cfg = dict(PRESETS["50m"])
    cfg["vocab_size"] = 50304

    m_kda = build_arch("kda", cfg, seed=42, extra_overrides={"kda_chunk_size": 16})
    p_kda = m_kda.count_parameters()
    m_n7 = build_arch(
        "nexus7_kda",
        cfg,
        seed=42,
        extra_overrides={
            "kda_chunk_size": 16,
            "use_householder": True,
            "use_gated_v0": True,
            "use_logn_mla": True,
            "use_novelty": False,
            "use_x0_skip": False,
        },
    )
    m_gdn = build_arch("qwen_gdn", cfg, seed=42, extra_overrides={"kda_chunk_size": 16})
    m_agdn = build_arch("anchor_gdn", cfg, seed=42, extra_overrides={"kda_chunk_size": 16, "logn_ref_len": 1024})
    m_tf = build_arch("transformer", cfg, seed=42, extra_overrides={"tf_target_params": p_kda})

    assert abs(m_n7.count_parameters() - p_kda) / p_kda < 0.002
    assert abs(m_tf.count_parameters() - p_kda) / p_kda < 0.002
    assert abs(m_gdn.count_parameters() - p_kda) / p_kda < 0.015
    assert 0 < (m_agdn.count_parameters() - m_gdn.count_parameters()) / m_gdn.count_parameters() < 0.001

    # Verify KV/state compression at L=1024 (analytical & measured on real 68M tensors!)
    x_long = torch.randint(1, 50304, (1, 1024))
    with torch.no_grad():
        _, st_tf, _ = m_tf.forward_sequence(x_long, state=None)
        _, st_n7, _ = m_n7.forward_sequence(x_long, state=None)
        _, st_gdn, _ = m_gdn.forward_sequence(x_long, state=None)
        _, st_agdn, _ = m_agdn.forward_sequence(x_long, state=None)
    b_tf = _estimate_state_bytes(st_tf)
    b_n7 = _estimate_state_bytes(st_n7)
    b_gdn = _estimate_state_bytes(st_gdn)
    b_agdn = _estimate_state_bytes(st_agdn)
    assert b_agdn == b_gdn, f"AnchorGDN must add 0 state bytes vs Qwen-GDN (got {b_agdn} vs {b_gdn})"
    # At L=1024, 12L TransformerPP has 12 full K+V caches; NEXUS-7 has 3 MLA (d/2) + 9 fixed S matrices!
    assert b_tf > b_n7 * 2.5, f"Expected NEXUS-7 << TransformerPP state at 1K (got TF={b_tf}, N7={b_n7})"
    assert b_tf > b_gdn * 1.8, f"Expected Qwen-GDN < TransformerPP state at 1K (got TF={b_tf}, GDN={b_gdn})"

    # Verify full 68M QwenGDNHybrid, AnchorGDNHybrid & TransformerPP survive a real bf16 forward+backward+MuonAdamW step!
    for name, m in [("qwen_gdn", m_gdn), ("anchor_gdn", m_agdn), ("transformer", m_tf)]:
        opt = MuonAdamW(m, muon_lr=1.5e-2, adam_lr=2.0e-3, momentum=0.95, weight_decay=1e-2)
        xb = torch.randint(1, 50304, (1, 64))
        yb = torch.randint(1, 50304, (1, 64))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            lg, _, _ = m.forward_sequence(xb, state=None)
            loss = F.cross_entropy(lg.float().reshape(-1, 50304), yb.reshape(-1))
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
        opt.step()
        assert math.isfinite(float(loss.item())) and math.isfinite(gn), f"68M {name} NaN in bf16 step!"


def test_gold_eval_262k_nonoverlapping_and_downstream():
    # 1. Verify >=262K non-overlapping chunk coverage across 1K/4K/8K/16K on 2.5M val tokens
    val_len = 2_500_000
    for L in (1024, 4096, 8192, 16384):
        starts = select_nonoverlapping_starts(val_len, L, target_tokens=262_144)
        assert len(starts) * L >= 262_144
        for a, b in zip(starts, starts[1:]):
            assert b - a >= L, f"Overlap detected at L={L}: {a} -> {b}"
        assert starts[-1] + L + 1 < val_len

    # 2. Verify GPT-2 BPE NIAH prompt construction up to 16K (when tiktoken is installed)
    for ov in (False, True):
        cases = build_niah_cases(vocab_size=50304, seq_len=16384, n_cases=3, overwrite=ov)
        assert len(cases) == 3
        for c in cases:
            assert len(c.prompt_ids) == 16384
            assert 0 <= c.target_id < 50304
            if ov:
                assert c.stale_id is not None and c.stale_id != c.target_id

    # 3. Run all gold_eval functions on a small model and verify non-destructive S3 probe
    cfg = _small_cfg(vocab=256)
    model = build_arch("nexus7_kda", cfg, seed=7, extra_overrides={"kda_chunk_size": 16})
    w_before = model.tok_emb.weight.detach().clone()

    rng = np.random.default_rng(1)
    val_arr = rng.integers(1, 256, size=4096, dtype=np.uint16)
    ev1 = evaluate_bpb_with_se(model, val_arr, seq_len=64, bytes_per_tok=3.0, device=torch.device("cpu"), amp_dtype=None, target_tokens=512, return_per_seq=True)
    assert ev1["status"] == "ok" and ev1["eval_tokens"] == 512 and ev1["val_bpb_se"] >= 0.0
    diff = paired_bpb_diff(ev1["per_seq_bpb"], [x + 0.02 for x in ev1["per_seq_bpb"]])
    assert abs(diff["delta_bpb"] + 0.02) < 1e-4 and diff["a_beats_b_frac"] == 1.0

    niah_c = evaluate_niah(model, 256, torch.device("cpu"), None, eval_lens=(64, 128), n_cases=6, overwrite=False)
    niah_o = evaluate_niah(model, 256, torch.device("cpu"), None, eval_lens=(64, 128), n_cases=6, overwrite=True)
    assert "64" in niah_c and "128" in niah_c
    assert "exact_acc_se" in niah_c["128"]
    assert "latest_minus_stale_logp" in niah_o["128"] and "latest_vs_stale_acc_se" in niah_o["128"]

    st_zs = evaluate_zero_shot_state_tracking(model, 256, torch.device("cpu"), None, op_counts=(4, 8), n_cases=8)
    assert "swap_4" in st_zs and "exact_acc_se" in st_zs["swap_4"] and "choice3_acc_se" in st_zs["swap_8"]

    st_s3 = evaluate_state_tracking_probe(model, 256, torch.device("cpu"), None, train_steps=4, bs=4, train_len=8, eval_lens=(8, 16), eval_n=128)
    assert st_s3["eval_n"] == 128
    assert st_s3["horizons"]["16"]["n_eval"] == 128 and "final_acc_se" in st_s3["horizons"]["16"]
    # Confirm original model weights were NOT modified by S3 clone probe!
    assert torch.equal(w_before, model.tok_emb.weight.detach())

    # 4. Verify offline LAMBADA & HellaSwag exact scoring helpers
    lmb = score_lambada_items(
        model,
        ["The quick brown fox jumps over the lazy dog", "She opened the wooden door and walked inside"],
        vocab_size=256,
        device=torch.device("cpu"),
        amp_dtype=None,
    )
    assert lmb["status"] == "ok" and lmb["n_items"] == 2 and "word_ppl" in lmb and "exact_acc_se" in lmb
    hs = score_hellaswag_items(
        model,
        [
            {"ctx": "A man walks into a kitchen and", "endings": ["opens the fridge.", "flies to Mars.", "sleeps on water.", "melts into glass."], "label": 0},
            {"ctx": "A programmer fixes a failing test and", "endings": ["eats the keyboard.", "runs pytest again.", "deletes the ocean.", "paints the moon."], "label": 1},
        ],
        vocab_size=256,
        device=torch.device("cpu"),
        amp_dtype=None,
    )
    assert hs["status"] == "ok" and hs["n_items"] == 2 and "acc_norm" in hs and "acc_norm_se" in hs

    inf = evaluate_inference_scaling(model, 256, torch.device("cpu"), None, eval_lens=(64, 128), decode_steps=4)
    assert inf["128"]["state_kb"] > 0


def test_stage2_and_stage3_dry_runs_and_gold_eval_cli(tmp_path: Path):
    s2_json = tmp_path / "stage2_dry.json"
    s2_data = tmp_path / "data_s2"
    r2 = subprocess.run(
        [
            sys.executable,
            "rung2_gpu/run_stage2_ablation.py",
            "--dry-run",
            "--data-dir",
            str(s2_data),
            "--out-json",
            str(s2_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d2 = json.loads(s2_json.read_text(encoding="utf-8"))
    assert d2["peer_smoke"]["qwen_gdn"]["ok"] is True
    assert d2["peer_smoke"]["transformer"]["ok"] is True
    assert len(d2["models"]) == 3
    assert "paired_vs_kimi" in d2["models"][1]

    s3_json = tmp_path / "stage3_dry.json"
    s3_data = tmp_path / "data_s3"
    s3_ckpt = tmp_path / "ckpts_s3"
    r3 = subprocess.run(
        [
            sys.executable,
            "rung2_gpu/run_stage3_chinchilla.py",
            "--dry-run",
            "--data-dir",
            str(s3_data),
            "--ckpt-dir",
            str(s3_ckpt),
            "--out-json",
            str(s3_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d3 = json.loads(s3_json.read_text(encoding="utf-8"))
    assert len(d3["models"]) == 4  # kimi, nexus7, transformer, qwen_gdn!
    tags = {m["tag"] for m in d3["models"]}
    assert tags == {"kimi_kda_s42", "nexus7_s42", "transformer_s42", "qwen_gdn_s42"}

    # Verify standalone gold_eval.py loads a saved Stage 3 checkpoint cleanly!
    ckpts = sorted(s3_ckpt.glob("qwen_gdn_s42_step*.pt"))
    assert len(ckpts) >= 1
    ge_json = tmp_path / "ge_out.json"
    subprocess.run(
        [
            sys.executable,
            "rung2_gpu/gold_eval.py",
            "--ckpt",
            str(ckpts[-1]),
            "--data-dir",
            str(s3_data),
            "--eval-lens",
            "64,128",
            "--target-tokens",
            "256",
            "--niah-cases",
            "2",
            "--swap-cases",
            "2",
            "--s3-probe-steps",
            "2",
            "--s3-eval-n",
            "16",
            "--public-bench-n",
            "0",
            "--decode-steps",
            "2",
            "--device",
            "cpu",
            "--out-json",
            str(ge_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ge = json.loads(ge_json.read_text(encoding="utf-8"))
    assert ge["checkpoint"]["arch"] == "qwen_gdn"
    assert "niah_copy" in ge["gold_eval"] and "state_s3_probe" in ge["gold_eval"]

    # Verify Stage 5 AnchorGDN dry-run end-to-end (paired against saved qwen_gdn baseline checkpoint!)
    s5_json = tmp_path / "stage5_dry.json"
    s5_data = tmp_path / "data_s5"
    s5_ckpt = tmp_path / "ckpts_s5"
    subprocess.run(
        [
            sys.executable,
            "rung2_gpu/run_stage5_qwen_anchor.py",
            "--dry-run",
            "--baseline-ckpt",
            str(ckpts[-1]),
            "--data-dir",
            str(s5_data),
            "--ckpt-dir",
            str(s5_ckpt),
            "--out-json",
            str(s5_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d5 = json.loads(s5_json.read_text(encoding="utf-8"))
    assert len(d5["models"]) == 1
    assert d5["models"][0]["tag"] == "anchor_gdn_s42"
    assert "64" in d5["models"][0]["paired_vs_qwen_gdn_s42"]["code"]
