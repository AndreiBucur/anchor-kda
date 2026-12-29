"""Repeat the archived FP16 MPS diagnostic with bounded memory and finite checks."""
from pathlib import Path

import torch

from fast_decode import FastKDADecoder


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
        torch.mps.empty_cache()
        logits, ref, _ = model.forward_sequence(ids)
        if not torch.isfinite(logits).all().item():
            raise ValueError(f"nonfinite prefill at {length}")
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
                torch.mps.synchronize()
                if not torch.isfinite(logits).all().item():
                    raise ValueError(f"{mode} has nonfinite logits at {length}+{t}")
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


if __name__ == "__main__":
    torch.set_num_threads(3)
    print(torch.__version__)
    mps(Path("rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt"))
