"""Measure the direct gradient through reused values without updating any weights."""
from pathlib import Path
import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from paper.tier_a_causal_suite import HOLDOUT_CACHE, _load_verified_model

HERE = Path(__file__).parent


def split_gradient(model, ids, verify=False):
    first = next(b for b, kind in zip(model.blocks, model.block_types) if kind == "kda")
    original = first.forward_parallel
    links = {}

    def intercept(*args, **kwargs):
        x, state, v = original(*args, **kwargs)
        links["ordinary"] = v
        links["reused"] = v.detach().requires_grad_()
        return x, state, links["reused"]

    def forward():
        logits = model.forward_sequence(ids[None, :-1], state=None)[0][0]
        loss = F.cross_entropy(logits, ids[1:])
        assert torch.isfinite(loss)
        return logits, loss

    with patch.object(first, "forward_parallel", intercept):
        logits, loss = forward()
        indirect, direct = torch.autograd.grad(loss, (links["ordinary"], links["reused"]))
    total = indirect + direct
    if verify:
        def save_value(*args, **kwargs):
            result = original(*args, **kwargs)
            links["native"] = result[2]
            return result
        with patch.object(first, "forward_parallel", save_value):
            reference, reference_loss = forward()
            native, = torch.autograd.grad(reference_loss, (links["native"],))
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        torch.testing.assert_close(total, native, rtol=1e-4, atol=1e-7)
    return dict(ordinary_norm=indirect.norm().item(), direct_norm=direct.norm().item(),
                total_norm=total.norm().item(),
                cosine=F.cosine_similarity(indirect.flatten(), direct.flatten(), dim=0).item(),
                direct_over_ordinary=(direct.norm()/indirect.norm()).item(),
                total_over_ordinary=(total.norm()/indirect.norm()).item())


def run():
    torch.set_num_threads(2)
    data = json.loads(HOLDOUT_CACHE.read_text())
    digest = hashlib.sha256(HOLDOUT_CACHE.read_bytes()).hexdigest()
    archive = json.loads((HERE / "tier_a_results.json").read_text())
    assert digest == archive["tier_a_holdout.json_sha256"]
    result = dict(holdout_sha256=digest, torch=str(torch.__version__), device="cpu",
                  scoring="128 inputs and next-token losses at end of first 10 spans per domain",
                  verification="native logits and summed gradients on first span per domain", models={})
    for key in ("anchor_68m_s137", "anchor_164m_s42"):
        model, info = _load_verified_model(key, torch.device("cpu"))
        model.requires_grad_(False)
        first = next(b for b, kind in zip(model.blocks, model.block_types) if kind == "kda")
        first.qkv_proj.weight.requires_grad_(True)
        row = result["models"][key] = dict(sha256=info["sha256"])
        for domain in ("code", "eng"):
            rows = [split_gradient(model, torch.tensor(sp["tokens"][-129:]), verify=i == 0)
                    for i,sp in enumerate(data[domain+"_spans"][:10])]
            medians = {k:float(np.median([r[k] for r in rows])) for k in rows[0]}
            row[domain] = dict(per_span=rows, medians=medians)
            print(key, domain, medians, flush=True)
        del first, model
    return result


if __name__ == "__main__":
    (HERE / "preflight_gradient.json").write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
