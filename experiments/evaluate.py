"""Fresh ID-held-out evaluation and within-document interference contrasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import tiktoken
import torch

from experiments.pilot_eval import score


def contexts(docs):
    if len(docs) % 4:
        raise ValueError("Donors require groups of four")
    if docs.ndim != 2 or docs.shape[1] < 4097:
        raise ValueError(f"Expected 2D docs with width >= 4097, got {tuple(docs.shape)}")
    order = np.random.default_rng(20261213).permutation(len(docs))
    real = docs[order]
    groups = dict(short=real[:, -1025:], shifted=real[:, -1025:], real=real)
    for count in (1, 2):
        donor = real.copy()
        donor[:, :3072] = real[np.arange(len(real)) ^ count, :3072]
        groups[f"donor{count}"] = donor
    return order, groups


def labels(groups, eot):
    # Exclude targets available in either donor and count exact GPT-2 token repeats.
    masks = []
    for i, seq in enumerate(groups["real"]):
        distant = set(seq[:3072].tolist())
        recent = set(seq[3072:-512].tolist())
        unrelated = set(groups["donor1"][i, :3072].tolist()) | set(
            groups["donor2"][i, :3072].tolist()
        )
        row = []
        for t in seq[-512:]:
            row.append(t != eot and t in distant and t not in recent and t not in unrelated)
            recent.add(t)
        masks.append(row)
    return np.array(masks)


class Fresh:
    with_step = True

    def __init__(self, path, thorough=()):
        self.enc = tiktoken.get_encoding("gpt2")
        self.thorough = set(thorough)
        self.pools = {}
        for domain in ("code", "eng"):
            file = Path(path) / f"{domain}.npz"
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            meta = json.loads(file.with_suffix(".json").read_text())
            if digest != meta["sha256"]:
                raise ValueError("Holdout hash mismatch")
            with np.load(file) as data:
                indices, group = contexts(data["docs"])
                self.pools[domain] = (
                    data["packed"],
                    indices,
                    group,
                    labels(group, self.enc.eot_token),
                    digest,
                )

    @torch.no_grad()
    def __call__(self, model, device, step):
        model.eval()
        result = dict(means={}, per_span_bpb={}, source={}, distant={})
        trace = {}
        try:
            for domain, (packed, order, group, mask, digest) in self.pools.items():
                result["source"][domain] = digest
                values = result["per_span_bpb"][domain] = {}
                values["packed"] = score(model, device, packed, self.enc, "packed", trace)
                if step in self.thorough:
                    far = result["distant"][domain] = dict(
                        order=order.tolist(), counts=mask.sum(1).tolist()
                    )
                    for name, rows in group.items():
                        token_losses = []
                        mode = "donor" if name.startswith("donor") else name
                        values[name] = score(
                            model, device, rows, self.enc, mode, trace, token_losses=token_losses
                        )
                        far[name] = (np.array(token_losses) * mask).sum(1).tolist()
                result["means"][domain] = {k: float(np.mean(v)) for k, v in values.items()}
            if trace:
                result["gate_abs_and_neg_fraction"] = {
                    i: torch.stack(v).mean(0).tolist() for i, v in trace.items()
                }
            return result
        finally:
            model.train()
