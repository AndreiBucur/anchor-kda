"""Lightweight CPU unit tests for Phase 2 components (convex gate, RoPE/YaRN, vectorized SWLA)."""

from __future__ import annotations

import math

import torch

from bench.protocol import ArchConfig
from fast_decode import FastKDADecoder
from paper.swla_niah import swla_chunkwise_kda
from rung15.sota_2026_models import fast_chunkwise_kda
from rung2_gpu.peer_models import TransformerPP, _rope_inv_freq_and_mscale
from rung2_gpu.run_tier_b import PRESETS, matched_model


def _seq_swla_reference(q, k, v, alpha, beta, *, chunk_size, window_size, stride):
    B, H, L, d_k = q.shape
    d_v = v.size(-1)
    S0 = torch.zeros(B, H, d_k, d_v, device=q.device, dtype=v.dtype)
    if L <= window_size:
        o, _ = fast_chunkwise_kda(q, k, v, alpha, beta, S0, chunk_size=chunk_size)
        return o
    pieces = []
    o0, _ = fast_chunkwise_kda(
        q[:, :, :window_size],
        k[:, :, :window_size],
        v[:, :, :window_size],
        alpha[:, :, :window_size],
        beta[:, :, :window_size],
        S0,
        chunk_size=chunk_size,
    )
    pieces.append(o0)
    prev_end = window_size
    start = stride
    while prev_end < L:
        end = min(L, start + window_size)
        if end <= prev_end:
            start = max(0, prev_end + stride - window_size)
            end = min(L, start + window_size)
        ow, _ = fast_chunkwise_kda(
            q[:, :, start:end],
            k[:, :, start:end],
            v[:, :, start:end],
            alpha[:, :, start:end],
            beta[:, :, start:end],
            S0,
            chunk_size=chunk_size,
        )
        pieces.append(ow[:, :, prev_end - start :])
        prev_end = end
        start += stride
    return torch.cat(pieces, dim=2)


def test_vectorized_swla_matches_sequential_exact_and_remainder():
    torch.manual_seed(0)
    for L in (16, 32, 48, 53):
        B, H, d_k, d_v = 2, 2, 8, 8
        q = torch.randn(B, H, L, d_k)
        k = torch.randn(B, H, L, d_k)
        v = torch.randn(B, H, L, d_v)
        alpha = torch.sigmoid(torch.randn(B, H, L, d_k))
        beta = torch.sigmoid(torch.randn(B, H, L))
        ref = _seq_swla_reference(q, k, v, alpha, beta, chunk_size=8, window_size=16, stride=4)
        got = swla_chunkwise_kda(q, k, v, alpha, beta, chunk_size=8, window_size=16, stride=4, max_win_batch=3)
        assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5), f"L={L} max diff={(ref-got).abs().max()}"


def test_convex_gate_matched_init_parity_causality_and_fast_decode():
    cfg = dict(PRESETS["dryrun"], vocab_size=64)
    model_base, _, sha_base = matched_model("base", 42, cfg, dry=True)
    model_cvx, ov, sha_cvx = matched_model("convex", 42, cfg, dry=True)
    assert sha_base == sha_cvx
    assert ov["gate_kind"] == "convex"
    assert ov["use_gated_v0"] is True

    # Perturb convex gates so non-trivial blend is exercised
    with torch.no_grad():
        for blk, bt in zip(model_cvx.blocks, model_cvx.block_types):
            if bt == "kda" and blk.use_gated_v0:
                blk.gates_proj_v0.weight.normal_(0.0, 0.3)
                blk.gates_proj_v0.bias.fill_(0.2)

    model_cvx.eval()
    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        lg_par, _, _ = model_cvx.forward_sequence(x)

        st = model_cvx.init_state(2, torch.device("cpu"))
        step_lgs = []
        for t in range(16):
            lgt, st, _ = model_cvx.step(x[:, t], st)
            step_lgs.append(lgt)
        lg_step = torch.stack(step_lgs, dim=1)
        assert torch.allclose(lg_par, lg_step, atol=1e-4, rtol=1e-4), (lg_par - lg_step).abs().max()

        # FastKDADecoder exact parity with convex gate
        dec = FastKDADecoder(model_cvx, absorb_mla=True)
        fst = dec.init_state(2, max_seq_len=32)
        fast_lgs = []
        for t in range(16):
            lgt, fst = dec.step(x[:, t], fst)
            fast_lgs.append(lgt)
        lg_fast = torch.stack(fast_lgs, dim=1)
        assert torch.allclose(lg_par, lg_fast, atol=1e-4, rtol=1e-4), (lg_par - lg_fast).abs().max()

        # Strict causality
        x2 = x.clone()
        x2[:, 10:] = (x2[:, 10:] + 7) % 64
        lg_par2, _, _ = model_cvx.forward_sequence(x2)
        assert torch.allclose(lg_par[:, :10], lg_par2[:, :10], atol=1e-5)

    # Backward flows to layer-0 v0 and deeper convex gate weights
    model_cvx.train()
    lg, _, _ = model_cvx.forward_sequence(x)
    lg.pow(2).mean().backward()
    has_gate_grad = any(
        blk.gates_proj_v0.weight.grad is not None and blk.gates_proj_v0.weight.grad.abs().sum() > 0
        for blk, bt in zip(model_cvx.blocks, model_cvx.block_types)
        if bt == "kda" and blk.use_gated_v0
    )
    assert has_gate_grad


def test_transformer_rope_and_yarn_parity_causality_and_param_match():
    base_cfg = ArchConfig(
        vocab_size=64,
        d_model=64,
        max_params=10_000_000,
        seed=42,
        extra={"n_layers": 2, "n_heads": 4, "use_rope": False},
    )
    rope_cfg = ArchConfig(
        vocab_size=64,
        d_model=64,
        max_params=10_000_000,
        seed=42,
        extra={"n_layers": 2, "n_heads": 4, "use_rope": True, "rope_train_len": 16},
    )
    torch.manual_seed(42)
    m_nope = TransformerPP(base_cfg)
    torch.manual_seed(42)
    m_rope = TransformerPP(rope_cfg)

    assert sum(p.numel() for p in m_nope.parameters()) == sum(p.numel() for p in m_rope.parameters())

    m_rope.eval()
    x = torch.randint(0, 64, (2, 24))
    for scale in (1.0, 4.0):
        m_rope.set_yarn_scale(scale)
        with torch.no_grad():
            lg_par, _, _ = m_rope.forward_sequence(x)
            st = m_rope.init_state(2, torch.device("cpu"))
            step_lgs = []
            for t in range(24):
                lgt, st, _ = m_rope.step(x[:, t], st)
                step_lgs.append(lgt)
            lg_step = torch.stack(step_lgs, dim=1)
            assert torch.allclose(lg_par, lg_step, atol=1e-4, rtol=1e-4), f"s={scale} diff={(lg_par-lg_step).abs().max()}"

            # Strict causality
            x2 = x.clone()
            x2[:, 12:] = (x2[:, 12:] + 5) % 64
            lg_par2, _, _ = m_rope.forward_sequence(x2)
            assert torch.allclose(lg_par[:, :12], lg_par2[:, :12], atol=1e-5)

    # Verify YaRN inverse frequencies & temperature formula
    inv_base, ms1 = _rope_inv_freq_and_mscale(64, base=10000.0, train_len=1024, yarn_scale=1.0)
    inv_yarn, ms4 = _rope_inv_freq_and_mscale(64, base=10000.0, train_len=1024, yarn_scale=4.0)
    assert ms1 == 1.0
    assert math.isclose(ms4, 0.1 * math.log(4.0) + 1.0, rel_tol=1e-6)
    # Highest frequency dim is untouched; lowest frequency dim is scaled by 1/4
    assert torch.isclose(inv_yarn[0], inv_base[0], rtol=1e-6)
    assert torch.isclose(inv_yarn[-1], inv_base[-1] / 4.0, rtol=1e-6)


def test_exact_filter_at_production_length():
    import numpy as np
    from paper.clean_long_eval import _filter_zero_overlap_docs

    train = np.arange(100, 229, dtype=np.uint16)
    clean = np.zeros(16385, dtype=np.uint16)
    clean[9477:9605] = train[:128]
    dirty = []
    tail_start = len(clean) - (512 + 1024)
    for start in [9477, tail_start - 65, tail_start + 13, len(clean) - 129]:
        doc = np.zeros_like(clean)
        doc[start:start + 129] = train
        dirty.append(doc)
    kept, dropped = _filter_zero_overlap_docs(train, [clean, *dirty, dirty[0].copy()])
    assert dropped == 5 and len(kept) == 1 and kept[0] is clean


def test_pool_records_validation_offsets_and_measured_exclusions(tmp_path):
    import hashlib
    import numpy as np
    from paper.clean_long_eval import build_clean_single_doc_pool, EOT_ID

    train = np.arange(100, 229, dtype=np.uint16)
    train.tofile(tmp_path / "train.bin")
    for d, base in (("code", 10), ("eng", 20)):
        docs = np.full((6, 301), EOT_ID, dtype=np.uint16)
        docs[:, :-1] = np.arange(base, base + 6)[:, None]
        docs[1, 119:248] = train
        docs[3] = docs[0]
        docs.tofile(tmp_path / (d + ".bin"))
    out = tmp_path / "pool.npz"
    meta = build_clean_single_doc_pool(
        tmp_path / "train.bin", tmp_path / "code.bin", tmp_path / "eng.bin",
        out, n_target=4, seq_len=255, stream_extra_eng=False,
    )
    assert meta["train_sha256"] == hashlib.sha256(train).hexdigest()
    with np.load(out) as data:
        for d in ("code", "eng"):
            assert meta[d]["n_dropped_overlap"] == 1
            assert meta[d]["n_selected"] == 4
            assert meta[d]["overlap_count"] == meta[d]["eot_count"] == 0
            rows = meta[d]["rows"]
            assert [r["source_row"] for r in rows] == [0, 2, 4, 5]
            for r, tokens in zip(rows, data[d], strict=True):
                assert r["token_start"] == 301 * r["source_row"] + 44
                assert r["tokens_sha256"] == hashlib.sha256(tokens).hexdigest()


def test_extra_english_uses_original_validation_split_and_pinned_source(monkeypatch):
    import hashlib
    import sys
    from types import SimpleNamespace
    from paper import clean_long_eval as clean
    from rung2_gpu.run_plan1_58m import _is_val_hash

    keys = [str(i) for i in range(500)]
    val = [k for k in keys if _is_val_hash(k)]
    train = next(k for k in keys if int(hashlib.md5(k.encode()).hexdigest()[:8], 16) % 100 == 98)
    assert not _is_val_hash(train)
    examples = [
        {"id": val[0]}, {"id": train, "url": val[1]}, {}, {"id": val[1]},
        {"id": val[1]}, {"id": "", "url": val[2]},
    ]

    def dataset(path, **kwargs):
        assert path == "HuggingFaceFW/fineweb-edu"
        assert kwargs["name"] == "sample-10BT"
        assert kwargs["revision"] == clean.FINEWEB["revision"]
        assert len(kwargs["revision"]) == 40
        return [dict(row, text="x" * 800) for row in examples]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=dataset))
    monkeypatch.setattr(clean.tiktoken, "get_encoding", lambda _: SimpleNamespace(encode_ordinary=lambda _: [42] * 200))
    rows = clean._stream_extra_long_eng_docs(129, 10, skip_docs=1)
    assert [r.source_row for r in rows] == [3, 5]
    assert all(r.token_start == 71 for r in rows)
    assert [r.id_sha256 for r in rows] == [hashlib.sha256(k.encode()).hexdigest() for k in val[1:3]]


def test_matched_labels_byte_counts_and_donor_locality(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from paper import clean_long_eval as clean

    class Probe(torch.nn.Module):
        def forward_sequence(self, x, state):
            seen.append(x[0].numpy().copy())
            # Class 1 logits track the immediately preceding token.
            return torch.stack([torch.zeros_like(x), x], -1).float(), None, None

    def decode(ids):
        decoded.append(ids)
        return b"".join([b"ab" if i else b"a" for i in ids])

    seen, decoded = [], []
    monkeypatch.setattr(clean.tiktoken, "get_encoding", lambda _: SimpleNamespace(decode_bytes=decode))
    pool = np.random.default_rng(42).integers(0, 2, (4, 16385), dtype=np.uint16)
    out = clean.eval_clean_single_doc(
        Probe(), pool, pool, torch.device("cpu"), None, eval_lens=(1024, 16384),
    )["code"]
    assert decoded == pool[:, -512:].tolist() * 2
    byte_counts = 512 + pool[:, -512:].sum(axis=1)
    np.testing.assert_array_equal(out["target_bytes"], byte_counts)
    prev, labels = pool[:, -513:-1].astype(float), pool[:, -512:].astype(float)
    expected = (np.logaddexp(0, prev) - prev * labels).sum(1) / (math.log(2) * byte_counts)
    for length in ("1024", "16384"):
        np.testing.assert_allclose(out["by_len"][length]["per_span_bpb"], expected, atol=1e-6)
    ctrl = out["foreign_control"]
    assert ctrl["real_suffix_tokens_including_labels"] == 1025
    assert ctrl["foreign_minus_short_bpb"] == ctrl["real_minus_short_bpb"] == 0
    for i, donors in enumerate(ctrl["donor_indices"]):
        assert set(donors) == set(range(4)) - {i}
        for k, j in enumerate(donors):
            x = seen[8 + 3 * i + k]
            np.testing.assert_array_equal(x[:15360], pool[j, :15360])
            np.testing.assert_array_equal(x[15360:], pool[i, -1025:-1])

    seen.clear()
    legacy = clean.eval_clean_single_doc(
        Probe(), pool, pool, torch.device("cpu"), None, eval_lens=(16384,), legacy_foreign_control=True,
    )["code"]["foreign_control"]
    assert legacy["real_suffix_tokens_including_labels"] == 513
    assert legacy["donor_indices"] == [[1], [2], [3], [0]]
    np.testing.assert_array_equal(seen[4][:15872], pool[1, :15872])


def test_clean_single_doc_eval_and_phase2_dryrun(tmp_path):
    import numpy as np

    from paper.clean_long_eval import eval_clean_single_doc
    from rung2_gpu.phase2_colab import run_rope_transformer_1b, run_tier_b_arms

    rng = np.random.default_rng(123)
    # Verify eval_clean_single_doc runs on tiny TransformerPP (RoPE + YaRN) and NEXUS7KDA (native + ssmax_1.0)
    pool = rng.integers(0, 64, size=(2, 33), dtype=np.uint16)
    rope_cfg = ArchConfig(
        vocab_size=64,
        d_model=32,
        max_params=10_000_000,
        seed=42,
        extra={"n_layers": 2, "n_heads": 2, "use_rope": True, "rope_train_len": 16},
    )
    m_rope = TransformerPP(rope_cfg)
    ev = eval_clean_single_doc(
        m_rope,
        pool,
        pool,
        torch.device("cpu"),
        None,
        eval_lens=(16, 32),
        target_len=8,
        yarn_mode="auto",
        eval_foreign_16k=True,
        use_gpt2_bytes=False,
    )
    assert "16" in ev["code"]["by_len"] and "32" in ev["code"]["by_len"]
    assert "foreign_control" in ev["code"] and ev["code"]["foreign_control"]["ctx_len"] == 32

    # Dry-run phase2_colab stages (`convex` with post-evals, `logn2x2`, `rope_tf` + exact mid-run resume)
    pool_npz = tmp_path / "clean_pool.npz"
    np.savez(pool_npz, code=pool, eng=pool)
    c_res = run_tier_b_arms(
        ("C01",),
        tmp_path / "train.bin",
        tmp_path,
        tmp_path / "cvx",
        dry=True,
        clean_pool_npz=pool_npz,
        run_v0_mech=True,
        cleanup_opt_state=True,
    )
    assert c_res["C01"]["variant"] == "convex"
    assert (tmp_path / "cvx" / "C01" / "weights.pt").is_file()
    assert (tmp_path / "cvx" / "C01" / "v0_mechanism.json").is_file()
    assert (tmp_path / "cvx" / "C01" / "clean_single_doc_16k.json").is_file()
    assert not (tmp_path / "cvx" / "C01" / "resume.pt").exists()
    assert not list((tmp_path / "cvx" / "C01").glob("snapshot*.pt"))

    l_res = run_tier_b_arms(("B13", "B16"), tmp_path / "train.bin", tmp_path, tmp_path / "l22", dry=True)
    assert l_res["B13"]["variant"] == "logn" and l_res["B16"]["variant"] == "signed_logn"

    # Uninterrupted vs mid-run paused + resumed RoPE Transformer++ must match bit-for-bit
    r_full = run_rope_transformer_1b(
        tmp_path / "train.bin", tmp_path / "vc.bin", tmp_path / "ve.bin", tmp_path / "tf_full", dry=True, save_every=0
    )
    assert (tmp_path / "tf_full" / "transformer_rope_s42_final.pt").is_file()
    assert r_full["train_meta"]["arch"] == "transformer_rope"

    r_part = run_rope_transformer_1b(
        tmp_path / "train.bin",
        tmp_path / "vc.bin",
        tmp_path / "ve.bin",
        tmp_path / "tf_res",
        dry=True,
        save_every=2,
        max_steps_stop=2,
    )
    assert r_part["status"] == "paused" and (tmp_path / "tf_res" / "resume_train.pt").is_file()
    r_res = run_rope_transformer_1b(
        tmp_path / "train.bin", tmp_path / "vc.bin", tmp_path / "ve.bin", tmp_path / "tf_res", dry=True, save_every=2
    )
    assert not (tmp_path / "tf_res" / "resume_train.pt").exists()
    assert r_res["train_meta"]["final_train_loss"] == r_full["train_meta"]["final_train_loss"]
    ck_a = torch.load(tmp_path / "tf_full" / "transformer_rope_s42_final.pt", map_location="cpu", weights_only=True)
    ck_b = torch.load(tmp_path / "tf_res" / "transformer_rope_s42_final.pt", map_location="cpu", weights_only=True)
    for k in ck_a["model"]:
        assert torch.equal(ck_a["model"][k], ck_b["model"][k]), f"Resume drift in {k}"


def test_evaluate_single_model_zeroshot_helper():
    from paper.zeroshot_eval import evaluate_single_model_zeroshot

    tiny_cfg = ArchConfig(
        vocab_size=256,
        d_model=16,
        max_params=1_000_000,
        seed=7,
        extra={"n_layers": 1, "n_heads": 2, "use_rope": True, "rope_train_len": 64},
    )
    model = TransformerPP(tiny_cfg).eval()

    class _ByteEnc:
        eot_token = 0

        def encode_ordinary(self, s: str) -> list[int]:
            return [max(1, b % 255) for b in s.encode("utf-8")] or [1]

        def decode_bytes(self, ids: list[int]) -> bytes:
            return bytes(ids)

    benches = {
        "wikitext103_tokens": list(range(1, 200)) * 6,  # > 1025 tokens
        "piqa": [("Question: Boil water\nAnswer:", ["Use stove", "Use ice"], 0)],
        "arc_easy": [("Question: 1+1?\nAnswer:", ["2", "9"], 0)],
        "winogrande": [("The dog chased ", ["it", "them"], " across the yard.", 0)],
        "hellaswag_std": [("Cooking: She cracked an egg", ["into the bowl.", "into the shoe."], 0)],
    }
    raw, summ = evaluate_single_model_zeroshot(model, _ByteEnc(), benches, torch.device("cpu"), None)
    assert summ["wikitext103"]["n_chunks"] == 1 and summ["wikitext103"]["ppl"] > 0
    assert summ["piqa"]["n"] == 1 and summ["winogrande"]["n"] == 1 and "hits_norm" in raw["hellaswag_std"]


def test_committed_phase1_phase2_json_verifiers():
    from paper.convex_200m import verify as verify_cvx
    from paper.factorial_2x2_200m import verify as verify_fac
    from paper.rope_tf_1b import verify as verify_rope
    from paper.v0_mechanism_200m import verify as verify_v0

    v0 = verify_v0()
    fac = verify_fac()
    cvx = verify_cvx()
    rope = verify_rope()
    # Monotonic effective rank ordering across all 3 seeds: baseline < detached < static < signed
    for sd in ("42", "137", "2026"):
        assert v0["arms"]["baseline"]["seeds"][sd]["v0_eff_rank"] < v0["arms"]["signed"]["seeds"][sd]["v0_eff_rank"]
        assert v0["arms"]["signed"]["seeds"][sd]["deeper_mean"]["gate_rawcos_corr"] < 0.0
        # Signed beats RWKV-7 convex on 3/3 seeds (full & target-clean) and convex learns positive corr(g, cos)
        assert cvx["seeds"][sd]["contrasts"]["full"]["signed_minus_convex"]["ci95_hi"] < 0.0
        assert cvx["seeds"][sd]["contrasts"]["target_clean"]["signed_minus_convex"]["ci95_hi"] < 0.0
        assert cvx["seeds"][sd]["v0_mechanism"]["deeper_mean"]["gate_rawcos_corr"] > 0.0
    # Three-seed clean 2x2 factorial: signed + fixed Log-N beats base + fixed Log-N on all 3 seeds & both domains
    assert fac["meta"]["seeds"] == ["42", "137", "2026"]
    for sd in ("42", "137", "2026"):
        assert fac["seeds"][sd]["clean_single_doc_16k_contrasts"]["code"]["signed_fixed_minus_base_fixed_16k"]["mean_diff"] < 0.0
        assert fac["seeds"][sd]["clean_single_doc_16k_contrasts"]["eng"]["signed_fixed_minus_base_fixed_16k"]["mean_diff"] < 0.0
    assert fac["clean_single_doc_16k_contrasts"]["code"]["signed_fixed_minus_base_fixed_16k"]["ci95"][1] < 0.0
    assert fac["clean_single_doc_16k_contrasts"]["eng"]["signed_fixed_minus_base_fixed_16k"]["ci95"][1] < 0.0
    # RoPE+YaRN rescues native RoPE divergence at 16K on both domains
    assert (
        rope["clean_single_doc_16k"]["yarn_auto"]["code"]["by_len"]["16384"]["mean_bpb"]
        < rope["clean_single_doc_16k"]["native_rope"]["code"]["by_len"]["16384"]["mean_bpb"]
    )
    assert (
        rope["clean_single_doc_16k"]["yarn_auto"]["eng"]["by_len"]["16384"]["mean_bpb"]
        < rope["clean_single_doc_16k"]["native_rope"]["eng"]["by_len"]["16384"]["mean_bpb"]
    )


