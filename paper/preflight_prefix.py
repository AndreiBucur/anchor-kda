"""4K prefix replacement on complete documents in the existing Tier A development cache."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import tiktoken
import torch

from paper.preflight_slices import interval
from paper.tier_a_causal_suite import (
    HOLDOUT_CACHE, _clear_mem, _load_verified_model, _pick_device, _score_identical_targets,
)

HERE = Path(__file__).parent


def samples(data, domain, enc):
    # Reassemble the contiguous test stream. Drop the incomplete final document.
    stream = np.concatenate([sp["tokens"] for sp in data[domain + "_spans"]])
    ends = np.flatnonzero(stream == enc.eot_token)
    starts = np.r_[0, ends[:-1] + 1]
    pool = starts[ends - starts >= 4097]
    order = np.random.default_rng(20261212).permutation(pool)
    assert len(order) % 2 == 0
    docs = [stream[start:start+4097].tolist() for start in order]
    assert len({tuple(seq[:3072]) for seq in docs}) == len(docs)
    def span(seq):
        return dict(tokens=seq, target_bytes=len(enc.decode_bytes(seq[-512:])))
    real = [span(seq) for seq in docs]
    donor = [span(docs[i ^ 1][:3072] + seq[3072:]) for i, seq in enumerate(docs)]
    assert all(a["tokens"][-1025:] == b["tokens"][-1025:] for a,b in zip(real,donor))
    return order.tolist(), real, donor


def contrasts(values):
    short, real, donor = (np.array(values[k]) for k in ("short", "real", "donor"))
    return {"real_minus_short": real - short, "donor_minus_real": donor - real,
            "donor_minus_short": donor - short}


def summarize(values):
    # Bootstrap reciprocal pairs together because a donor is also a target document.
    return {k: interval(v.reshape(-1, 2).mean(1)) for k, v in values.items()}


@torch.no_grad()
def run(progress=None):
    data = json.loads(HOLDOUT_CACHE.read_text())
    saved = json.loads((HERE / "tier_a_results.json").read_text())
    digest = hashlib.sha256(HOLDOUT_CACHE.read_bytes()).hexdigest()
    assert digest == saved["tier_a_holdout.json_sha256"]
    enc = tiktoken.get_encoding("gpt2")
    device = _pick_device()
    result = dict(device=str(device), torch=str(torch.__version__), holdout_sha256=digest,
                  seed=20261212, models={}, domains={}, scaling="ssmax_1.0", scoring="final 512 targets")
    for role in ("kimi", "anchor"):
        key = role + "_68m_s137"
        model, info = _load_verified_model(key, device)
        assert info["sha256"] == saved["a6_lambada"]["pairs"]["68m_s137"][role+"_sha256"]
        result["models"][key] = info["sha256"]
        for domain in ("eng", "code"):
            offsets, real, donor = samples(data, domain, enc)
            row = result["domains"].setdefault(domain, dict(document_offsets=offsets))
            assert row["document_offsets"] == offsets
            scores = {}
            for mode, spans, n in (("short", real, 1024), ("real", real, 4096), ("donor", donor, 4096)):
                start = time.monotonic()
                sc = _score_identical_targets(model, spans, n, 512, device, logn_mode="ssmax_1.0")
                scores[mode] = sc["per_span_bpb"]
                if progress:
                    row[role] = dict(per_doc_bpb=scores)
                    progress.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                print(key, domain, mode, len(spans), sc["exact_bpb"], round(time.monotonic()-start,1), flush=True)
            row[role] = dict(per_doc_bpb=scores, contrasts=summarize(contrasts(scores)))
        del model
        _clear_mem(device)
    for domain,row in result["domains"].items():
        a, k = (contrasts(row[role]["per_doc_bpb"]) for role in ("anchor", "kimi"))
        row["anchor_minus_kimi"] = summarize({key: a[key]-k[key] for key in a})
        print(domain, row["anchor_minus_kimi"])
    return result


if __name__ == "__main__":
    progress = HERE / "preflight_prefix.partial.json"
    result = run(progress)
    (HERE / "preflight_prefix.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    progress.unlink()
