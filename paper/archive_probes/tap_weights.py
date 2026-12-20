"""Descriptive energy of convolution coefficients. No activation or loss claims."""

import gc
import hashlib
import io
import json
import subprocess

import torch

from paper.archive_probes.route_probe import CACHE, HERE, expected, file_sha

TAGS = ("B01", "B03", "B02", "B04", "D01", "D02")


def summarize(state):
    rows = {}
    for k, w in state.items():
        if not k.endswith(".conv_w"):
            continue
        assert w.shape == (1536, 4)
        index = int(k.split(".")[1])
        layer = rows[index] = {}
        for name, a in zip(("q", "k", "v"), w.double().chunk(3, dim=0)):
            energy = a.square().sum(0)
            layer[name] = {
                "lag_fraction": float(energy[:3].sum() / energy.sum()),
                "rms": (energy / len(a)).sqrt().tolist(),
            }
    assert len(rows) == 9 and 0 in rows
    return rows


def extract(age, tag):
    sha = expected(age, tag)
    if age == 40:
        path = CACHE / "pilot40" / tag / "resume.pt"
        assert file_sha(path) == sha
        model = torch.load(path, weights_only=True, map_location="cpu", mmap=True)[
            "model"
        ]
    else:
        path = CACHE / "continuation200/results" / tag / "resume.pt.zst"
        h = hashlib.sha256()
        with io.BytesIO() as data:
            with subprocess.Popen(
                ["zstd", "-qdc", str(path)], stdout=subprocess.PIPE
            ) as p:
                while buf := p.stdout.read(4 << 20):
                    h.update(buf)
                    data.write(buf)
                assert p.wait() == 0 and h.hexdigest() == sha
            data.seek(0)
            model = torch.load(data, map_location="cpu", weights_only=True)["model"]
    return {"sha": sha, "layers": summarize(model)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = {}
    for age in (40, 200):
        for tag in TAGS:
            result = extract(age, tag)
            out[f"{age}_{tag}"] = result
            print(
                age,
                tag,
                [round(a["lag_fraction"], 5) for a in result["layers"][0].values()],
                flush=True,
            )
            gc.collect()
    (HERE / "tap_weights.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
