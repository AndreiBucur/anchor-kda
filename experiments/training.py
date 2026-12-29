"""Matched initialization, training, restart and gradient control branches."""

import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.backbone import PRESETS, build_arch
from experiments.backbone import MemmapTokenStream as MemmapTokenStream
from experiments.optimizer import MuonAdamW

# Same 1B-token schedule for full and truncated runs, rounded down to whole steps.
SEEDS = (42, 137, 2026)
BATCH_TOKENS = 32768
VARIANTS = ("base", "signed", "static", "positive", "logn", "signed_logn", "signed_logn_hh")


def plan():
    rows = [(name, seed, 1000) for seed in SEEDS for name in VARIANTS[:2]]
    rows += [
        (name, seed, 200)
        for name in VARIANTS[2:]
        for seed in (SEEDS[:2] if name.endswith("_hh") else SEEDS)
    ]
    return {f"B{i:02}": row for i, row in enumerate(rows, 1)}


PILOT = ("B01", "B02", "B07", "D01", "B03", "B04", "B08", "D02")
EXTRA_GATES = {
    f"{prefix}{i:02}": (name, seed, 40)
    for prefix, name in (("T", "half_tanh"), ("R", "rectified"))
    for i, seed in enumerate(SEEDS[:2], 1)
}
DETACHED = {"D01": ("detached", 42, 200), "D02": ("detached", 137, 200)}


def matched_model(name, seed, cfg, dry):
    overrides = dict(
        detach_v0=name == "detached",
        use_householder=name.endswith("_hh"),
        use_gated_v0=name not in ("base", "logn"),
        gate_kind=name
        if name in ("positive", "static", "half_tanh", "rectified", "convex")
        else "signed",
        use_logn_mla="logn" in name,
        logn_ref_len=1024,
        use_novelty=False,
        use_novelty_alpha=False,
        use_x0_skip=False,
        kda_chunk_size=16 if dry else 64,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        ref = build_arch("kda", cfg, seed, {"kda_chunk_size": overrides["kda_chunk_size"]})
        torch.random.default_generator.manual_seed(seed)
        model = build_arch("nexus7_kda", cfg, seed, overrides)
    shared = ref.state_dict()
    # B19/20 change the beta multiplier only. Copy the reference bias (-0.5)
    # as well, even though the historical expanded-beta recipe used -1.2.
    incompatible = model.load_state_dict(shared, strict=False)
    if incompatible.unexpected_keys or any(
        not any(part in key for part in ("gates_proj_v0", "static_gate", "logn_alpha"))
        for key in incompatible.missing_keys
    ):
        raise RuntimeError(f"Unexpected reference mapping: {incompatible}")
    candidate = model.state_dict()
    for key, tensor in shared.items():
        if not torch.equal(tensor, candidate[key]):
            raise RuntimeError(f"Unmatched shared tensor: {key}")
    digest = hashlib.sha256()
    for key, tensor in shared.items():
        digest.update(key.encode())
        digest.update(tensor.numpy().tobytes())
    return model, overrides, digest.hexdigest()


def train(
    tag,
    root,
    stream,
    vocab,
    dry,
    *,
    stop=None,
    resume=False,
    evaluate=None,
    data_sha=None,
    eval_steps=None,
    snapshots=(),
    branch=None,
    inspect_start=None,
    arm=None,
):
    name, seed, millions = arm or (plan() | DETACHED | EXTRA_GATES)[tag]
    torch.manual_seed(seed)
    device = torch.device("cpu" if dry else "cuda")
    preset = "dryrun" if dry else "50m"
    cfg = dict(PRESETS[preset], vocab_size=vocab)
    model, overrides, init_sha = matched_model(name, seed, cfg, dry)
    folder = root / tag
    folder.mkdir(exist_ok=resume)
    model.to(device).train()
    opt = MuonAdamW(model, muon_lr=0.015, adam_lr=0.002, momentum=0.95, weight_decay=0.01)
    bs, length, accum = (1, 32, 1) if dry else (8, 1024, 4)
    horizon = 5 if dry else 10**9 // BATCH_TOKENS
    end = (5 if millions == 1000 else 2) if dry else millions * 10**6 // BATCH_TOKENS
    milestones = (
        {1, 2, end} if dry else {int(m * 10**6 // BATCH_TOKENS) for m in (40, 200, millions)}
    )
    warmup = 1 if dry else 400
    rng = np.random.default_rng(2026 + seed)
    batches = hashlib.sha256()
    previous = 0
    elapsed = 0.0
    restart = folder / "resume.pt"
    if stop is not None:
        if not 1 <= stop <= end:
            raise ValueError(f"Invalid stopping step {stop} for {tag}")
        end = stop
        milestones.add(stop)

    def next_batch():
        x, y = stream.sample_batch(bs, length, rng)
        batches.update(x.numpy().tobytes())
        batches.update(y[:, -1].numpy().tobytes())
        return x, y

    if resume:
        ck = torch.load(restart, map_location="cpu", weights_only=True)
        if (
            ck["tag"],
            ck["shared_sha256"],
            ck["data_sha256"],
            ck["extra_overrides"],
            ck["dry_run"],
        ) != (tag, init_sha, data_sha, overrides, dry):
            raise ValueError("Incompatible checkpoint or data")
        previous, elapsed = ck["step"], ck["wall_s"]
        if previous >= end:
            raise ValueError("Requested prefix already reached")
        # Reconstruct the exact running SHA-256 without deserializing hash internals.
        for _ in range(previous * accum):
            next_batch()
        if rng.bit_generator.state != ck["sampler"] or batches.hexdigest() != ck["batch_sha256"]:
            raise ValueError("Training stream mismatch")
        model.load_state_dict(ck["model"])
        opt.adam.load_state_dict(ck["adam"])
        for dst, src in zip(opt.bufs, ck["muon"], strict=True):
            dst.copy_(src)
        torch.set_rng_state(ck["cpu_rng"])
        if not dry:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    if branch:
        if not resume or name not in ("signed", "detached"):
            raise ValueError("Gradient switches require a signed or detached source")
        from experiments.gradient_controls import switch

        switch(model, branch)
    if inspect_start:
        inspect_start(model, device, previous)
    if eval_steps is None:
        eval_steps = {1, 2} if dry else {400, 610, 1220}
    milestones.update(snapshots)
    start = time.monotonic()
    clipped = 0
    window = 0
    if not dry:
        torch.cuda.reset_peak_memory_stats()
    for step in range(previous + 1, end + 1):
        scale = (
            step / warmup
            if step <= warmup
            else 0.05 + 0.475 * (1 + math.cos(math.pi * (step - warmup) / (horizon - warmup)))
        )
        opt.set_lr_scale(scale)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            x, y = next_batch()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=not dry):
                logits = model.forward_sequence(x.to(device), state=None)[0]
                loss = F.cross_entropy(logits.float().flatten(0, 1), y.to(device).flatten()) / accum
            step_loss = step_loss + loss.detach()
            loss.backward()
            del logits
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        clipped = clipped + (norm > 1.0).int()
        window += 1
        check_dev = evaluate is not None and step in eval_steps
        if (
            step % 100 == 0
            or step in milestones
            or check_dev
            or (not dry and step - previous in (1, 25, 50))
        ):
            record = dict(
                tag=tag,
                variant=name,
                seed=seed,
                step=step,
                tokens=step * bs * length * accum,
                batch_sha256=batches.hexdigest(),
                shared_sha256=init_sha,
                lr_scale=scale,
                loss=step_loss.item(),
                grad_norm=norm.item(),
                clip_fraction=clipped.item() / window,
                data_sha256=data_sha,
                wall_s=elapsed + time.monotonic() - start,
                dry_run=dry,
                peak_bytes=0 if dry else torch.cuda.max_memory_allocated(),
            )
            record["tokens_per_s"] = record["tokens"] / record["wall_s"]
            if previous:
                record.update(
                    resumed_from=previous, segment_s=record["wall_s"] - elapsed, branch=branch
                )
            clipped = window = 0
            if check_dev:
                dev = (
                    evaluate(model, device)
                    if not getattr(evaluate, "with_step", False)
                    else evaluate(model, device, step)
                )
                (folder / f"dev{step}.json").write_text(json.dumps(dev, allow_nan=False))
                record["dev"] = dev["means"]
            print(json.dumps(record), flush=True)
            with (folder / "progress.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
        if step in milestones:
            signature = root / f"shared_{seed}_{step}.json"
            expected = {key: record[key] for key in ("batch_sha256", "shared_sha256", "lr_scale")}
            if signature.exists():
                if json.loads(signature.read_text()) != expected:
                    raise RuntimeError(f"Matched prefix mismatch for {tag} at step {step}")
            else:
                signature.write_text(json.dumps(expected))
            payload = dict(
                **record,
                arch="nexus7_kda",
                preset=preset,
                extra_overrides=overrides,
                model=model.state_dict(),
            )
            if branch:
                # A switch is an isolated diagnostic. Never resume from it as a main arm.
                continue
            if step == stop or step in snapshots:
                destination = folder / f"snapshot{step}.pt" if step in snapshots else restart
                payload.update(
                    adam=opt.adam.state_dict(),
                    muon=opt.bufs,
                    sampler=rng.bit_generator.state,
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=None if dry else torch.cuda.get_rng_state(),
                )
                torch.save(payload, destination.with_suffix(".tmp"))
                destination.with_suffix(".tmp").replace(destination)
            else:
                torch.save(payload, folder / f"step{step}.pt")
