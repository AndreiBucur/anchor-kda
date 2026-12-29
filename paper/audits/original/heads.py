"""Exploratory within-head analysis. Run with PYTHONPATH=. and the archive path."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from paper.v0_mechanism_200m import ARM_SPECS, _load_200m_checkpoint


@torch.no_grad()
def measure(model, windows):
    pooled, centered, heads = [], [], []
    for row in windows:
        x = x0 = model.tok_emb(row[None])
        v0 = None
        for kind, block, state in zip(
            model.block_types,
            model.blocks,
            model.init_state(1, row.device)["layers"],
            strict=True,
        ):
            if kind == "mla":
                x, _ = block.forward_parallel(x, x0=x0)
                continue
            before = x
            x, _, raw = block.forward_parallel(x, state, v0=v0, x0=x0)
            if v0 is None:
                v0 = raw
                continue
            if block.use_x0_skip:
                raise ValueError("Unexpected skip")
            g = block.value_gate(block.norm1(before))[0].T.double()
            c = F.cosine_similarity(raw[0], v0[0], dim=-1).double()
            if g.shape != c.shape or not torch.isfinite(g + c).all():
                raise ValueError("Invalid head or token axis")
            pooled.append(
                float(torch.corrcoef(torch.stack((g.flatten(), c.flatten())))[0, 1])
            )
            g, c = [z - z.mean(1, keepdim=True) for z in (g, c)]
            denom = g.norm(dim=1) * c.norm(dim=1)
            valid = denom > 1e-10
            heads.extend(((g * c).sum(1)[valid] / denom[valid]).tolist())
            if (g.norm() * c.norm()) > 1e-10:
                centered.append(float((g * c).sum() / (g.norm() * c.norm())))
    return {
        "pooled": float(np.mean(pooled)),
        "centered": float(np.mean(centered)) if centered else None,
        "mean_head_r": float(np.mean(heads)) if heads else None,
        "n_defined": len(heads),
        "n_negative": sum(r < 0 for r in heads),
    }


def main(root):
    torch.set_num_threads(3)
    original = json.loads(Path("paper/v0_mechanism_200m.json").read_text())
    convex = json.loads(Path("paper/convex_200m.json").read_text())
    audit = json.loads(Path(__file__).with_name("report.json").read_text())
    rows, keep = [], []
    for d in ("code", "eng"):
        path = root / "runs/hold200" / (d + ".npz")
        with path.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != original["meta"]["hold200_sha256"][d]
            ):
                raise ValueError("Wrong panel")
        ids = original["meta"]["clean_" + d + "_indices"]
        rows.extend(np.load(path)["packed"][ids, :1024])
        keep.extend(i not in audit["panels"]["hold_" + d]["full_hits"] for i in ids)
    windows = torch.from_numpy(np.array(rows, dtype=np.int64))
    out = {
        "device": "cpu FP32",
        "original_n": len(rows),
        "filtered_n": sum(keep),
        "arms": {},
    }
    for arm in ("signed", "convex", "static"):
        specs = ARM_SPECS.get(
            arm,
            [
                (s, "convex", f"C0{i}", "weights.pt")
                for i, s in enumerate(("42", "137", "2026"), 1)
            ],
        )
        rec = out["arms"][arm] = {}
        for seed, run, tag, file in specs:
            print(arm, seed, file=sys.stderr, flush=True)
            if arm == "convex":
                sha = convex["seeds"][seed]["weights_sha256"]
                folder = root / "phase2_colab"
            else:
                sha = original["arms"][arm]["seeds"][seed]["sha256"]
                folder = root / "runs" / run / "results"
            model, _ = _load_200m_checkpoint(
                run, tag, file, sha, torch.device("cpu"), folder
            )
            rec[seed] = measure(model, windows[keep])
            del model
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
