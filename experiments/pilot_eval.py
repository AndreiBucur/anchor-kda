"""Small paired development evaluation during the Tier B prefixes."""

import hashlib
import json
import math
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F


def pools(path, enc, count=32, packed=64):
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    cursor = packed * 1025
    ends = np.flatnonzero(ids[cursor:] == enc.eot_token) + cursor
    starts = ends[:-1][np.diff(ends) >= 4098] + 1
    order = np.random.default_rng(20261212).permutation(starts)[:count]
    order = order[: len(order) // 2 * 2]
    if len(order) < 2:
        raise ValueError(f"No document pairs in {path}")
    docs = np.stack([ids[i : i + 4097] for i in order])
    donors = docs.copy()
    donors[:, :3072] = docs[np.arange(len(docs)) ^ 1, :3072]
    if not np.array_equal(docs[:, -1025:], donors[:, -1025:]):
        raise ValueError("Donor prefix changed the evaluation suffix")
    return (
        dict(
            packed=ids[:cursor].reshape(packed, 1025),
            short=docs[:, -1025:],
            shifted=docs[:, -1025:],
            real=docs,
            donor=donors,
        ),
        dict(offsets=order.tolist(), sha256=hashlib.sha256(ids).hexdigest()),
    )


def fixed_scaling(offset):
    def apply(q, pos):
        scale = (torch.log(pos + offset + 1.0) / math.log(1025.0)).clamp(min=1.0)
        return q * scale.to(q.dtype)

    return apply


@torch.no_grad()
def score(model, device, seqs, enc, mode, trace, token_losses=None):
    losses = []
    with ExitStack() as stack:
        # Keep the vocabulary projection small and compute identical 512 targets.
        hook = model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -512:],))
        stack.callback(hook.remove)
        for i, (block, kind) in enumerate(zip(model.blocks, model.block_types)):
            if kind == "mla" and mode in ("real", "donor", "shifted"):
                scale = fixed_scaling(3072 if mode == "shifted" else 0)
                if hasattr(block, "_apply_logn"):
                    stack.enter_context(patch.object(block, "use_logn_mla", True))
                    stack.enter_context(patch.object(block, "_apply_logn", scale))
                else:
                    # Plain Kimi MLA exposes normalized queries as [B, L, H, d].
                    def scale_query(module, args, q, apply=scale):
                        pos = torch.arange(1, q.shape[1] + 1, device=q.device).view(1, -1, 1, 1)
                        return apply(q, pos)

                    stack.callback(block.q_norm.register_forward_hook(scale_query).remove)
            if getattr(block, "use_gated_v0", False) and mode == "packed":

                def record(h, gate=block.value_gate, index=i):
                    g = gate(h)
                    trace.setdefault(index, []).append(
                        torch.stack([g.abs().mean(), (g < 0).float().mean()])
                    )
                    return g

                stack.enter_context(patch.object(block, "value_gate", record))
        for start in range(0, len(seqs), 4):
            rows = seqs[start : start + 4]
            batch = torch.tensor(rows.astype(np.int64), device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model.forward_sequence(batch[:, :-1], state=None)[0]
            target = batch[:, -512:]
            nll = F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), reduction="none")
            if token_losses is not None:
                token_losses.extend(nll.view_as(target).cpu().tolist())
            byte_counts = [len(enc.decode_bytes(row[-512:].tolist())) for row in rows]
            losses.extend(
                (nll.view_as(target).sum(1).cpu().numpy() / np.log(2) / byte_counts).tolist()
            )
            del logits, nll
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite development score")
    return losses


def make_evaluator(data, root):
    enc = tiktoken.get_encoding("gpt2")
    sets, manifest = {}, {}
    for domain in ("code", "eng"):
        sets[domain], manifest[domain] = pools(data / f"val_{domain}.bin", enc)
    (root / "dev_manifest.json").write_text(json.dumps(manifest, indent=2))

    def evaluate(model, device):
        model.eval()
        result = dict(means={}, per_span_bpb={})
        trace = {}
        try:
            for domain, group in sets.items():
                scores = result["per_span_bpb"][domain] = {}
                for mode, seqs in group.items():
                    scores[mode] = score(model, device, seqs, enc, mode, trace)
                result["means"][domain] = {k: float(np.mean(v)) for k, v in scores.items()}
            if trace:
                result["gate_abs_and_neg_fraction"] = {
                    i: torch.stack(v).mean(0).tolist() for i, v in trace.items()
                }
            return result
        finally:
            model.train()

    return evaluate
