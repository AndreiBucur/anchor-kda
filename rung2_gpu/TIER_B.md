# Matched Tier B comparison

The training runner has no provisioning code. Its default action prints the plan.
Run from the repository root. The CPU dry run trains miniature models in temporary storage and discards them.

```bash
python3 -m rung2_gpu.run_tier_b
python3 -m rung2_gpu.run_tier_b --dry-run
```

| Runs | Change relative to local KDA | Seeds | Token target |
|---|---|---|---|
| B01–06 | Alternating baseline and signed dynamic gate | 42, 137, 2026 | 1B |
| B07–09 | Static signed per-head gate | 42, 137, 2026 | 200M |
| B10–12 | Positive sigmoid gate, initial value 0.05 | 42, 137, 2026 | 200M |
| B13–15 | Learned Log-N | 42, 137, 2026 | 200M |
| B16–18 | Signed dynamic gate and learned Log-N | 42, 137, 2026 | 200M |
| B19–20 | Same as B16–17 with doubled sigmoid write rate | 42, 137 | 200M |

Every run copies the same-seed KDA state, checks equality of all shared tensors, and uses the same cosine schedule and mixed data stream for that seed. B19–20 keep the shared beta bias at −0.5. This isolates the multiplier and differs from the historical −1.2 initialization. The positive gate changes both the allowed range and the initial activation. A difference from the signed gate would not isolate sign alone.

Training on a provisioned CUDA host requires FLA with working KDA backward, datasets, tiktoken, scipy and einops. Use `--runs B01,B02` for the first pair and pass a dedicated `--root`. Each directory is single-use. The runner saves FP32 state dictionaries at steps 1220, 6103 and, for full runs, 30517. These are evaluation checkpoints. Optimizer state is omitted. Preserve the data directory, checkpoint files and JSONL progress logs before deprovisioning. Provisioning, spend limits, transfers and termination are outside the training command.

Evaluate each pair separately in a PyTorch environment without FLA for FP32 reference scoring. Supply both same-step files to `python3 -m rung2_gpu.eval_tier_b BASE.pt VARIANT.pt --data-dir ROOT/data --out PAIR.json`. The evaluator checks the seed, token count, LR scale, initial-state digest, and cumulative batch digest. It compares normal and fixed Log-N scoring at 1K and 16K on 128 disjoint packed spans per domain. The separate single-document analysis uses up to 128 qualifying documents remaining in the validation cache. Its realized sample count can be much smaller, especially for English. Fewer than two spans triggers an explicit skip. LAMBADA uses all 5,153 items.

Report per-seed differences first. The primary comparisons are native 1K, common fixed Log-N at 16K, and full LAMBADA exact accuracy in B01–06. Compare short treatments only against the matching 200M prefix. Report the single-document results separately and retain the realized counts. Within-checkpoint intervals measure span or item uncertainty only.

## Matched 40M pilot

The pilot uses one Secure Cloud GPU with a $2 total budget and a $0.95 hourly ceiling. The local launcher requests a provider stop time at 112 minutes, starts cleanup earlier, and verifies that the named pod has disappeared. It mirrors the exact training stream and restart checkpoints locally. A complete run needs approximately 8 GB of available disk. Use a new directory for the launch.

```bash
python3 -m rung2_gpu.run_tier_b --pilot --dry-run
python3 -m pytest -q tests/test_tier_b_pilot.py
```

On an already provisioned GPU, `python3 -m rung2_gpu.run_tier_b --pilot --root pilot` runs B01, B02, B07, D01 (seed 42) and B03, B04, B08, D02 (seed 137). D01 and D02 detach only the reused first KDA value in the signed model. They are exploratory additions to the original 20 jobs. All eight arms use 1,220 updates of 32,768 tokens, a 400-step warmup and the same 1B-token schedule. Training uses BF16 autocast with TF32 enabled. Training samples windows with replacement. Counts refer to token presentations.

Development measurements at steps 400, 610 and 1,220 are for screening. The main pilot comparison is the same-seed change in mean loss on 64 packed 1K windows in each domain, averaging the two domain means equally. Each window contributes its final 512 targets. Report each seed, domain and variant. Compare signed to baseline first, then signed to static and detached. A negative signed-minus-control value favors signed. Check for consistent directions in both seeds at 20M and 40M. Where evidence is mixed, retain the affected pairs through the 200M comparison before choosing a mechanism. Treat early training results as provisional.

For a separate interference check, take up to 32 complete documents per domain after the packed development slice. Pair them reciprocally with a fixed seed. Use the same last 512 targets for short (1K), shifted short (1K with 4K query scaling positions), real (4K) and donor (4K with a 3,072-token same-domain prefix from another document). Apply the common fixed Log-N rule past position 1,024. Compare donor minus shifted to assess interference at matched query scaling and donor minus real for the benefit of relevant history. Use the reciprocal pair as the sampling unit. Scores use CUDA BF16 during the pilot. Independent final evaluation requires separate held-out document IDs and FP32 scoring.

Each completed prefix produces `resume.pt`, including model, AdamW state, Muon momentum, sampler, torch RNG states and matching digests. Preserve the entire output directory. With the original data and code, a later `--resume --runs B01,B02 --root pilot` continues both to 1B. Resuming the static and detached tags continues to 200M. A miniature CPU test checks exact restart parity. CUDA kernels can introduce differences across hosts.

## Third feedback pair (prepared, not yet run on a GPU)

The [replication plan](../paper/archive_probes/REPLICA_DESIGN.md) fixes the third seed and endpoints. The default `python3 -m rung2_gpu.replicate_feedback` only runs a tiny synthetic CPU wiring check. The explicit `--replication` option in [secure_pilot.py](secure_pilot.py) selects the dedicated Secure Cloud job. It is mutually exclusive with `--continuation`. This branch is capped at 120 minutes and rejects a quoted compute rate above $0.90/h. It transfers one verified training archive and a fixed 180-window evaluation panel, checks the data on both ends and downloads two final weight files without optimizer state. A live launch requires a current private credential file, the archived inputs and enough free space. A local dry run provides no training evidence at 68M.
