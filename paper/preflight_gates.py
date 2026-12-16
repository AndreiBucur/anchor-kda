"""Exploratory fixed-checkpoint sign/magnitude factorial; no training or Tier B holdout."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch

from paper.tier_a_causal_suite import (
    HOLDOUT_CACHE, _clear_mem, _load_verified_model, _paired_bootstrap_ci, _pick_device,
    forward_instrumented,
)

HERE = Path(__file__).parent


def factorial(g, sign, rms):
    """Factor original gates into sign and absolute magnitude, each dynamic or fixed."""
    return {"native": g, "fixed_sign": sign * g.abs(),
            "fixed_magnitude": g.sign() * rms, "both_fixed": sign * rms}


def paired(delta):
    return _paired_bootstrap_ci(delta, np.zeros_like(delta))


@torch.no_grad()
def run():
    data = json.loads(HOLDOUT_CACHE.read_text())
    saved = json.loads((HERE / "tier_a_results.json").read_text())
    digest = hashlib.sha256(HOLDOUT_CACHE.read_bytes()).hexdigest()
    assert digest == saved["tier_a_holdout.json_sha256"]
    device = _pick_device()
    out = dict(device=str(device), torch=str(torch.__version__), holdout_sha256=digest,
               calibration="first 2048 tokens of first 4 calibration spans per domain",
               scoring="last 512 targets in 1024-input suffixes, first 10 Tier A spans per domain",
               models={})
    for key, prev in saved["a2_a4_a5"]["models"].items():
        model, info = _load_verified_model(key, device)
        assert info["sha256"] == prev["sha256"]
        result = out["models"][key] = {"sha256": info["sha256"]}
        calibration = {}
        for sp in data["code_cal"][:4] + data["eng_cal"][:4]:
            x = torch.tensor([sp["tokens"][:2048]], device=device)
            _, diag = forward_instrumented(model, x, collect_v0_cal=True, last_k_logits=1)
            for i, g in diag["v0_cal_raw"].items():
                calibration.setdefault(i, []).append(g)
        constants = {}
        for i, blocks in calibration.items():
            cat = torch.cat(blocks, dim=1)
            sign = torch.where(cat.mean(1) < 0, -1., 1.)
            constants[i] = sign, cat.square().mean(1).sqrt()
        result["heads"] = {str(i): dict(sign=s.tolist(), rms=r.tolist()) for i,(s,r) in constants.items()}
        for domain in ("code", "eng"):
            scores = {k: [] for k in ("native", "fixed_sign", "fixed_magnitude", "both_fixed")}
            changes, energy, total = 0, 0., 0.
            n = 0
            for sp in data[domain + "_spans"][:10]:
                x = torch.tensor([sp["tokens"][-1025:-1]], device=device)
                y = torch.tensor(sp["tokens"][-512:], device=device)

                def loss(logits):
                    return float(torch.nn.functional.cross_entropy(logits[0], y, reduction="sum")) / (
                        np.log(2) * sp["target_bytes"])

                logits, diag = forward_instrumented(model, x, collect_v0_cal=True, last_k_logits=512)
                scores["native"].append(loss(logits))
                # Replay causal gates from the original pass to prevent indirect gate changes
                # at deeper layers. Only g changes. All subsequent hidden states are recomputed.
                traces = {}
                for i, g in diag["v0_cal_raw"].items():
                    s, r = constants[i]
                    traces[i] = factorial(g, s[:, None], r[:, None])
                    changes += int((g*s[:, None] < 0).sum())
                    energy += float(g[g*s[:, None] < 0].square().sum())
                    total += float(g.square().sum())
                    n += g.numel()

                for arm in scores:
                    if arm == "native" and len(scores["native"]) != 1:
                        continue
                    # Every block reads its own [batch, token, head] trace. No input
                    # from a later position is used to set a gate at an earlier one.
                    with ExitStack() as stack:
                        for i, modes in traces.items():
                            gate = modes[arm].expand(-1, x.shape[1]).T[None].to(device)
                            stack.enter_context(patch.object(model.blocks[i], "value_gate",
                                                             lambda h, gate=gate: gate, create=True))
                        replay, _ = forward_instrumented(model, x, last_k_logits=512)
                    if arm == "native":
                        torch.testing.assert_close(replay, logits, rtol=0, atol=1e-5)
                    else:
                        scores[arm].append(loss(replay))
            a = {k: np.array(v) for k,v in scores.items()}
            for arm, ref in [("native", "full"), ("both_fixed", "const_rms_v0")]:
                old = prev["a2_interventions"][domain]["1024"][ref]["per_span_bpb"]
                np.testing.assert_allclose(a[arm], old, atol=1e-4, rtol=0)
            deltas = {k: paired(v - a["native"]) for k,v in a.items() if k != "native"}
            deltas["sign_cost_minus_magnitude_cost"] = paired(a["fixed_sign"] - a["fixed_magnitude"])
            deltas["interaction"] = paired(a["both_fixed"] - a["fixed_sign"] - a["fixed_magnitude"] + a["native"])
            result[domain] = dict(per_span_bpb=scores, paired=deltas, opposite_sign_fraction=changes/n,
                                  opposite_gate_squared_fraction=energy/total)
            print(key, domain, {k: v["mean_diff"] for k,v in deltas.items()},
                  "opposite fraction", round(changes/n, 4), flush=True)
        del model
        _clear_mem(device)
    return out


if __name__ == "__main__":
    path = HERE / "preflight_gates.json"
    payload = run()
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
