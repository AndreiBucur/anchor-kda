"""Matched initialization, training, restart and gradient control branches."""

import hashlib
import json
import math
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.backbone import PRESETS, build_arch
from experiments.backbone import MemmapTokenStream as MemmapTokenStream
from experiments.optimizer import MuonAdamW

# Same 1B-token schedule for full and truncated runs, rounded down to whole steps.
RECIPE = tomllib.loads(Path(__file__).with_name("configs").joinpath("matched.toml").read_text())
ARMS = {k: v for k, v in RECIPE.items() if isinstance(v, dict)}
BATCH_TOKENS = 32768


def plan():
    return {
        tag: (arm["variant"], seed, 200)
        for arm in ARMS.values()
        for tag, seed in zip(arm["tags"], RECIPE["seeds"], strict=True)
    }


_VALID_VARIANTS = frozenset(
    {
        "base",
        "signed",
        "detached",
        "static",
        "convex",
        "half_tanh",
        "rectified",
        "positive",
        "logn",
        "signed_logn",
        "signed_hh",
        "signed_logn_hh",
    }
)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{time.monotonic_ns()}")
    tmp.write_text(text)
    tmp.replace(path)


def matched_model(name, seed, cfg, dry):
    if name not in _VALID_VARIANTS:
        raise ValueError(f"Unknown matched variant {name!r}; expected one of {sorted(_VALID_VARIANTS)}")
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


def _check_resume_fields(ck, dry):
    """Reject weight-only files before replaying the input stream."""
    if not isinstance(ck, dict):
        raise ValueError("Resume requires a full training checkpoint")
    required = {
        "tag", "seed", "variant", "extra_overrides", "dry_run", "step", "wall_s",
        "shared_sha256", "batch_sha256", "model", "adam", "muon", "sampler", "cpu_rng",
    }
    if not dry:
        required.add("cuda_rng")
    missing = {key for key in required if ck.get(key) is None}
    if "data_sha256" not in ck:  # Synthetic dry runs store a null digest.
        missing.add("data_sha256")
    if missing:
        raise ValueError(
            "Resume requires a full training checkpoint. Missing fields: "
            + ", ".join(sorted(missing))
        )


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
    checkpoint=None,
    expected_step=None,
    inputs=None,
    control=None,
    initial_rule=None,
):
    name, seed, millions = arm or plan()[tag]
    torch.manual_seed(seed)
    device = torch.device("cpu" if dry else "cuda")
    preset = "dryrun" if dry else "50m"
    cfg = dict(PRESETS[preset], vocab_size=vocab)
    model, overrides, init_sha = matched_model(name, seed, cfg, dry)
    folder = root / tag
    model.to(device).train()
    opt = MuonAdamW(model, muon_lr=0.015, adam_lr=0.002, momentum=0.95, weight_decay=0.01)
    bs, length, accum = (1, 32, 1) if dry else (8, 1024, 4)
    horizon = 5 if dry else 10**9 // BATCH_TOKENS
    end = 5 if dry else millions * 10**6 // BATCH_TOKENS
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
        ck = torch.load(checkpoint or restart, map_location="cpu", weights_only=True)
        _check_resume_fields(ck, dry)
        if (
            ck["tag"],
            ck["seed"],
            ck["variant"],
            ck.get("initial_rule"),
            ck["data_sha256"],
            ck["extra_overrides"],
            ck["dry_run"],
        ) != (tag, seed, name, initial_rule, data_sha, overrides, dry):
            raise ValueError("Incompatible checkpoint or data")
        if inputs is not None and ck.get("inputs", inputs) != inputs:
            raise ValueError("Validation data differ from checkpoint")
        if expected_step is not None and ck["step"] != expected_step:
            raise ValueError("Snapshot step mismatch")
        if ck["shared_sha256"] != init_sha:
            # Loading replaces every weight. Preserve the provenance of the saved tensors.
            warnings.warn(
                "Fresh initialization differs. Continuing the saved initialization.", RuntimeWarning
            )
            init_sha = ck["shared_sha256"]
        previous, elapsed = ck["step"], ck["wall_s"]
        if isinstance(previous, bool) or not isinstance(previous, int) or previous < 1:
            raise ValueError("Invalid checkpoint step")
        if previous >= end:
            raise ValueError("Requested prefix already reached")
        if control is not None:
            for expected_step_key in (previous + 1, end):
                parent = control.get(expected_step_key)
                if parent is None:
                    raise ValueError(f"Missing control record for step {expected_step_key}")
                if parent.get("branch") is not None:
                    raise ValueError(f"Control record at step {expected_step_key} is itself a branch")
                if (
                    parent.get("tag") != tag
                    or parent.get("seed") != seed
                    or parent.get("variant") != name
                    or parent.get("initial_rule") != initial_rule
                    or parent.get("shared_sha256") != init_sha
                    or parent.get("data_sha256") != data_sha
                    or parent.get("inputs") != inputs
                ):
                    raise ValueError(f"Incompatible control record at step {expected_step_key}")
        model.load_state_dict(ck["model"])
        opt.adam.load_state_dict(ck["adam"])
        for dst, src in zip(opt.bufs, ck["muon"], strict=True):
            dst.copy_(src)
        # Reconstruct the exact running SHA-256 without deserializing hash internals.
        for _ in range(previous * accum):
            next_batch()
        if rng.bit_generator.state != ck["sampler"] or batches.hexdigest() != ck["batch_sha256"]:
            raise ValueError("Training stream mismatch")
        torch.set_rng_state(ck["cpu_rng"])
        if not dry:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    if branch or initial_rule:
        if branch and initial_rule:
            raise ValueError("Cannot switch a from-scratch intervention")
        if (branch and not resume) or name not in ("signed", "detached"):
            raise ValueError("Gradient switches require a signed or detached source")
        from experiments.gradient_controls import switch

        switch(model, branch or initial_rule)
    # A rejected restart must leave the destination available for a corrected retry.
    folder.mkdir(exist_ok=resume and checkpoint is None)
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
            or step - 1 in snapshots
            or step == previous + 1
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
                inputs=inputs,
                initial_rule=initial_rule,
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
                record["dev"] = dev["means"]
            if control is not None and step in (previous + 1, end):
                compare_control(record, control[step], first=(step == previous + 1))
            if check_dev:
                _atomic_write_text(folder / f"dev{step}.json", json.dumps(dev, allow_nan=False))
            print(json.dumps(record), flush=True)
            with (folder / "progress.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
        if step in milestones:
            signature = root / f"shared_{seed}_{step}.json"
            expected = {
                key: record[key]
                for key in ("batch_sha256", "shared_sha256", "lr_scale", "data_sha256", "inputs")
            }
            if signature.exists():
                if json.loads(signature.read_text()) != expected:
                    raise RuntimeError(f"Matched prefix mismatch for {tag} at step {step}")
            else:
                _atomic_write_text(signature, json.dumps(expected))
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
            if step == end or step in snapshots:
                payload.update(
                    adam=opt.adam.state_dict(),
                    muon=opt.bufs,
                    sampler=rng.bit_generator.state,
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=None if dry else torch.cuda.get_rng_state(),
                )
                destinations = [restart] if step == end else []
                if step in snapshots:
                    destinations.append(folder / f"snapshot{step}.pt")
                for destination in destinations:
                    tmp = destination.with_suffix(".tmp")
                    torch.save(payload, tmp)
                    tmp.replace(destination)
            else:
                destination = folder / f"step{step}.pt"
                tmp = destination.with_suffix(".tmp")
                torch.save(payload, tmp)
                tmp.replace(destination)


def compare_control(record, control, *, first):
    """Match a branch to its uninterrupted parent, including the first forward pass."""
    if control.get("branch") is not None:
        raise ValueError(f"Control record at step {record['step']} is itself a branch")
    for key in (
        "step",
        "tag",
        "variant",
        "initial_rule",
        "seed",
        "batch_sha256",
        "shared_sha256",
        "lr_scale",
        "data_sha256",
        "inputs",
    ):
        if record.get(key) != control.get(key):
            raise ValueError(f"Unmatched control {key} at step {record['step']}")
    if first and not math.isclose(record["loss"], control["loss"], rel_tol=0, abs_tol=2e-4):
        raise ValueError("First forward loss changed at the switch")
