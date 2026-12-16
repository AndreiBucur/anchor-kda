"""Third matched pair. No network provisioning. Synthetic CPU check by default."""

import argparse
import json
import math
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from rung2_gpu.continuation import digest
from rung2_gpu.run_tier_b import DETACHED, MemmapTokenStream, plan, train

TAGS = ("B06", "D03")
SEED = 2026


class Evaluate:
    def __init__(self, panels):
        self.panels = panels

    @torch.no_grad()
    def __call__(self, model, device):
        saved = model.training
        model.eval()
        block = model.blocks[0]
        original = block.forward_parallel
        result = {"means": {}, "per_span_bpb": {}}
        try:
            for level in (1.0, 0.5, 0.0):

                def scaled(*args, level=level, **kwargs):
                    y, st, source = original(*args, **kwargs)
                    return y, st, source * level

                with patch.object(block, "forward_parallel", scaled):
                    scores = {}
                    for d, (rows, sizes) in self.panels.items():
                        batches = []
                        for x in rows.split(4):
                            x = x.to(device)
                            with torch.autocast(
                                device.type,
                                dtype=torch.bfloat16,
                                enabled=device.type == "cuda",
                            ):
                                logits = model.forward_sequence(x[:, :-1])[0].float()
                            z = cross_entropy(
                                logits.flatten(0, 1),
                                x[:, 1:].reshape(-1),
                                reduction="none",
                            )
                            batches.append(z.view(len(x), -1).double().sum(-1).cpu())
                        value = torch.cat(batches) / (math.log(2) * sizes)
                        assert torch.isfinite(value).all()
                        scores[d] = value.tolist()
                    result["per_span_bpb"][str(level)] = scores
                    result["means"][str(level)] = float(
                        np.mean([np.mean(a) for a in scores.values()])
                    )
        finally:
            model.train(saved)
        return result


def run(root, dry):
    root.mkdir(exist_ok=True, parents=True)
    vocab = 4096 if dry else 50304
    if dry:
        panels = {
            d: (torch.arange(4 * 33).reshape(4, 33), torch.full((4,), 32))
            for d in ("code", "eng")
        }
        stream = MemmapTokenStream(None, vocab)
        sha = "synthetic"
    else:
        from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if not get_triton_status(device)[
            "fla_chunk_kda_active"
        ] or not run_triton_selftest(device).get("kda_fla_bf16_bwd_ok"):
            raise RuntimeError("CUDA preflight failed")
        hashes = json.loads((root / "hashes.json").read_text())
        for name in ("train.bin", "panels.npz"):
            if digest(root / name) != hashes[name]:
                raise RuntimeError("Input digest mismatch")
        sha = hashes["train.bin"]
        stream = MemmapTokenStream(str(root / "train.bin"), vocab)
        with np.load(root / "panels.npz") as data:
            panels = {
                d: (
                    torch.tensor(data[d], dtype=torch.long),
                    torch.tensor(data[d + "_bytes"]),
                )
                for d in ("code", "eng")
            }
        assert [len(x[0]) for x in panels.values()] == [85, 95]
    assert plan()["B06"][:2] == ("signed", SEED)
    end = 2 if dry else 6103
    with patch.dict(DETACHED, {"D03": ("detached", SEED, 200)}):
        for tag in TAGS:
            train(
                tag,
                root,
                stream,
                vocab,
                dry,
                stop=end,
                data_sha=sha,
                evaluate=Evaluate(panels),
                eval_steps={1, 2} if dry else {1220, 6103},
            )
            folder = root / tag
            ck = torch.load(
                folder / "resume.pt", weights_only=True, map_location="cpu", mmap=True
            )
            assert ck["seed"] == SEED and ck["step"] == end
            weights = folder / "weights.pt"
            torch.save(
                {
                    k: v
                    for k, v in ck.items()
                    if k not in ("adam", "muon", "cpu_rng", "cuda_rng", "sampler")
                },
                weights,
            )
            (folder / "complete.json").write_text(
                json.dumps({"sha256": digest(weights)})
            )
    final = [
        json.loads((root / t / f"dev{end}.json").read_text())["means"] for t in TAGS
    ]
    f, b = final
    return {
        "dry": dry,
        "advantage": b["1.0"] - f["1.0"],
        "excess": (f["0.0"] - f["1.0"]) - (b["0.0"] - b["1.0"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-root", type=Path)
    args = p.parse_args()
    if args.gpu_root:
        print(run(args.gpu_root, False))
    else:
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            print(run(Path(tmp), True))
