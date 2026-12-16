"""Small independent check of signed value geometry on the original calibration spans."""
import json
from pathlib import Path
import numpy as np
import torch

from paper.tier_a_causal_suite import HOLDOUT_CACHE, _load_verified_model, forward_instrumented, _pick_device


@torch.no_grad()
def main():
    data = json.loads(HOLDOUT_CACHE.read_text())
    device = _pick_device()
    result = {"device": str(device), "torch": str(torch.__version__),
              "sample": "first 2048 tokens of code_cal[:4] then eng_cal[:4]", "models": {}}
    for key in ("anchor_68m_s137", "anchor_164m_s42", "anchor_gdn_68m_s42"):
        model, info = _load_verified_model(key, device)
        spans = []
        for span in data["code_cal"][:4] + data["eng_cal"][:4]:
            x = torch.tensor([span["tokens"][:2048]], device=device)
            _, diag = forward_instrumented(model, x, collect_v0_geom=True, last_k_logits=1)
            spans.append(diag["v0_geom"])
        means = {}
        for li, row in spans[0].items():
            means[li] = {field: float(np.mean([s[li][field] for s in spans])) for field in row}
            r = means[li]
            assert abs(1 + r["cross_term"] + r["injection_energy"] - r["energy_ratio"]) < 1e-5
            print(key, li, round(r["cross_term"], 4), round(r["energy_ratio"], 4), flush=True)
        result["models"][key] = dict(sha256=info["sha256"], per_span=spans, mean=means)
        del model
    Path(__file__).with_name("geometry_check.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
