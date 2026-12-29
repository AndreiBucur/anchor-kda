from types import SimpleNamespace

import numpy as np
import torch

from experiments.pilot_eval import pools, score
from experiments.training import PRESETS, MemmapTokenStream, matched_model, train


def test_resume(tmp_path):
    stream = MemmapTokenStream(None, 4096)
    a, b = tmp_path / "continuous", tmp_path / "split"
    a.mkdir()
    b.mkdir()
    for tag in ("B02", "B07", "D01"):
        train(tag, a, stream, 4096, True, stop=2)
        train(tag, b, stream, 4096, True, stop=1)
        train(tag, b, stream, 4096, True, stop=2, resume=True)
        x, y = [torch.load(root / tag / "resume.pt", weights_only=True) for root in (a, b)]
        for field in ("sampler", "batch_sha256", "lr_scale", "loss"):
            assert x[field] == y[field]
        for field in ("model", "muon", "adam", "cpu_rng"):
            torch.testing.assert_close(x[field], y[field], rtol=0, atol=0)


def test_detach_only_cuts_gradient():
    models = [matched_model(k, 42, PRESETS["dryrun"], True)[0] for k in ("signed", "detached")]
    x = torch.arange(32)[None, :]
    for model in models:
        for b in model.blocks:
            if hasattr(b, "gates_proj_v0"):
                with torch.no_grad():
                    b.gates_proj_v0.bias.fill_(0.25)
    ys = [m.forward_sequence(x)[0] for m in models]
    torch.testing.assert_close(*ys, rtol=0, atol=0)
    for y in ys:
        y.square().sum().backward()
    a, b = models
    assert not torch.equal(a.blocks[0].qkv_proj.weight.grad, b.blocks[0].qkv_proj.weight.grad)
    for ba, bb in zip(a.blocks, b.blocks):
        if hasattr(ba, "gates_proj_v0"):
            torch.testing.assert_close(ba.gates_proj_v0.weight.grad, bb.gates_proj_v0.weight.grad)


def test_pilot_eval(tmp_path):
    enc = SimpleNamespace(eot_token=50256, decode_bytes=lambda tokens: bytes(len(tokens)))
    val = tmp_path / "val.bin"
    np.array(
        [4] * 1025 + [50256] + [1] * 4097 + [50256] + [2] * 4097 + [50256], dtype=np.uint16
    ).tofile(val)
    rows, _ = pools(val, enc, packed=1)
    assert np.array_equal(rows["donor"][:, :3072], rows["real"][::-1, :3072])
    model = matched_model("static", 42, PRESETS["dryrun"], True)[0].eval()
    trace = {}
    for mode in ("packed", "shifted"):
        assert len(score(model, torch.device("cpu"), rows[mode][:1], enc, mode, trace)) == 1
    assert trace and not any(
        b.use_logn_mla for b, t in zip(model.blocks, model.block_types) if t == "mla"
    )


def test_plain_kimi_4k_scaling():
    from experiments.backbone import build_arch

    cfg = dict(PRESETS["dryrun"], vocab_size=128)
    model = build_arch("kda", cfg, 42).eval()
    enc = SimpleNamespace(decode_bytes=lambda ids: bytes(len(ids)))
    x = np.arange(1025)[None, :] % 128
    vals = [
        score(model, torch.device("cpu"), x, enc, mode, {})
        for mode in ("short", "shifted", "short")
    ]
    assert vals[0] == vals[2] and vals[0] != vals[1]
