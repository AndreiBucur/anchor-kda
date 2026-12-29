"""Read-only numerical audit. Run from repository root with PYTHONPATH=. python3 <path>.

The CPU examples need no weights. Pass --checkpoint for the locally archived
164M AnchorKDA FP16 test on MPS. Pass --gdn-checkpoint for the 68M GDN CPU test. Only load a trusted local checkpoint.
"""

import argparse
from pathlib import Path

import torch

from anchor_kda import create_anchor_gdn
from fast_decode import FastKDADecoder, _rms_norm
from rung1.baselines_2026.gated_deltanet import RMSNorm
from rung15.fast_ops import fast_chunkwise_deltanet


@torch.no_grad()
def cpu():
    norm = RMSNorm(768).half()
    x = torch.ones(1, 768, dtype=torch.float16)
    x[0, 0] = 309.0
    eager = norm(x)
    fast = _rms_norm(x, norm.weight, norm.eps)
    print("Maximum absolute normalized outputs for a finite input with max 309")
    print(
        "FP16 eager",
        eager.abs().max().item(),
        "FP16 fast",
        fast.abs().max().item(),
        "FP32 reference",
        norm.float()(x.float()).abs().max().item(),
    )

    q = k = v = torch.ones(1, 1, 64, 1)
    alpha = torch.full((1, 1, 64), 0.99)
    beta = torch.full_like(alpha, 0.46)
    initial = torch.zeros(1, 1, 1, 1)
    _, state = fast_chunkwise_deltanet(q, k, v, alpha, beta, initial, chunk_size=64)
    r = 0.99 * (1 - 0.46)
    print(
        "GDN constant keys, C=64, final state",
        state.item(),
        "exact",
        0.46 * (1 - r**64) / (1 - r),
    )
    for chunk in (16, 64):
        m = create_anchor_gdn(
            "20m",
            seed=42,
            chunk_size=chunk,
            overrides={
                "d_model": 64,
                "n_layers": 4,
                "d_k": 16,
                "d_v": 16,
                "vocab_size": 128,
            },
        ).eval()
        x = torch.full((1, 64), 24)
        y, states, _ = m(x)
        st = None
        outputs = []
        for tok in x.T:
            out, st, _ = m.step(tok, st)
            outputs.append(out)
        z = torch.stack(outputs, dim=1)
        print(
            "GDN repeated input C",
            chunk,
            "logit error",
            (y - z).abs().max().item(),
            "argmax differences",
            (y.argmax(-1) != z.argmax(-1)).sum().item(),
            "layer 0 state error",
            (states["layers"][0][0] - st["layers"][0][0]).abs().max().item(),
        )


@torch.no_grad()
def mps(checkpoint):
    from paper.decode_bench import (
        _load_checkpoint_model,
        _make_state_at_len,
        _set_chunk_size,
    )

    torch.manual_seed(2026)
    prompt = torch.randint(0, 50304, (1, 32))
    gen = torch.randint(0, 50304, (1, 8))
    prefill = torch.randint(0, 50304, (1, 1024), device="mps")
    model, _ = _load_checkpoint_model(checkpoint, torch.device("cpu"))
    model.to(device="mps", dtype=torch.float16).eval()
    _set_chunk_size(model, 16)
    for ids, length in [(prompt.to("mps"), 32), (prefill, 1024), (prefill, 16384)]:
        logits, ref, _ = model.forward_sequence(ids)
        print(
            length,
            "prefill rows with all-zero logits",
            (logits.abs().amax(-1) == 0).sum().item(),
            "/",
            ids.size(1),
        )
        del logits
        for mode in ("eager", "fused_0byte", "fused_absorbed"):
            st = _make_state_at_len(model, ref, length)
            n = 8 if length == 32 else 38
            if mode != "eager":
                dec = FastKDADecoder(
                    model,
                    max_seq_len=length + n + 4,
                    absorb_mla=mode == "fused_absorbed",
                )
                st = dec.init_state_from_prefill(st)
            tok = torch.tensor([1337], device="mps")
            zero = []
            for t in range(n):
                if length == 32:
                    tok = gen[:, t].to("mps")
                if mode == "eager":
                    logits, st, _ = model.step(tok, st)
                else:
                    logits, st = dec.step(tok, st)
                zero.append(logits.abs().amax() == 0)
                tok = logits.argmax(-1)
            print(
                length,
                mode,
                "decode steps with all-zero logits",
                torch.stack(zero).sum().item(),
                "/",
                n,
            )
            if mode != "eager":
                del dec


@torch.no_grad()
def gdn_cpu(path):
    from rung2_gpu.eval_suite import _load_checkpoint_model

    model, _ = _load_checkpoint_model(path, torch.device("cpu"))
    x = torch.tensor([[198] * 64, [24] * 64, [220] * 64])
    st = None
    outputs = []
    for tok in x.T:
        out, st, _ = model.step(tok, st)
        outputs.append(out)
    z = torch.stack(outputs, dim=1)
    for chunk in (16, 64):
        for blk in model.blocks:
            if hasattr(blk, "chunk_size"):
                blk.chunk_size = chunk
        y, states, _ = model.forward_sequence(x)
        print(
            "Trained GDN C",
            chunk,
            "errors for tokens 198, 24 and 220",
            (y - z).abs().amax((1, 2)).tolist(),
            "argmax differences",
            (y.argmax(-1) != z.argmax(-1)).sum(1).tolist(),
            "max layer 0 state error",
            (states["layers"][0][0] - st["layers"][0][0]).abs().max().item(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gdn-checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    print(torch.__version__)
    cpu()
    if args.checkpoint:
        mps(args.checkpoint)
    if args.gdn_checkpoint:
        gdn_cpu(args.gdn_checkpoint)
