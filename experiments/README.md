# The 68M matched study

[Table 1 configurations](configs/matched.toml) · [Initialization and training](training.py) · [Evaluation](evaluate.py) · [Gradient controls](gradient_controls.py)

## Compare the six variants

| Public name | Change relative to the common KDA–MLA backbone | Run IDs in seed order 42, 137, 2026 |
|---|---|---|
| baseline | No value copy | B01, B03, B05 |
| signed | Token-dependent tanh gate, direct feedback | B02, B04, B06 |
| detached | Same gate and forward pass, copy detached before scaling | D01, D02, D03 |
| static | One learned tanh gate per recipient head | B07, B08, B09 |
| convex | Blend the two values with a sigmoid gate initialized at 0.05 | C01, C02, C03 |
| nonnegative | Clip negative tanh gates, using the right derivative at zero | T01, T02, T03 |

All use 12 layers of width 512 with eight heads. Every fourth layer starting at index 2 uses gated latent attention. The other layers use KDA. Shared Kimi weights are copied and checked tensor by tensor. Learned Log-N and the expanded write-rate range are disabled. The historical preset key `50m` with a 50,304-token vocabulary builds the 68M backbone.

The budget is 6,103 updates of 32,768 tokens. Each update accumulates four batches of eight 1,024-token sequences. Peak Muon and AdamW learning rates are 0.015 and 0.002, with 400 warmup steps and cosine decay over 30,517 steps. Gradients are clipped at 1. This is a deliberately truncated schedule. The launcher writes the model, training progress, batch hashes, initialization hashes and selected optimizer snapshots to a fresh run directory.

## Check the plan on CPU

```bash
python3 -m experiments.train --variant signed --seed 42 --dry-run
python3 -m anchor_kda.minimal
python3 -m pytest -q tests/test_anchor_numerics.py tests/test_continuation.py
```

The dry run prints the configuration without allocating a model. The tests exercise short synthetic sequences. To inspect actual matched initialization in the current environment, run `python3 -m experiments.check_init --seed 42`. Use `--require-archive` to fail on a historical digest mismatch.

## Inputs and exactness

The original training stream and validation pools are external. The expected [input digests](../paper/results/overlap_audit_exact.json) and [initialization and batch digests](../paper/results/trajectory.json) are included. Keep data outside Git. The defaults expect:

```text
data/
├── data/train.bin             # 1,010,004,790 GPT-2 token IDs, uint16
└── hold200/
    ├── code.npz
    ├── code.json
    ├── eng.npz
    └── eng.json
```

To attempt rebuilding from the public CodeParrot and FineWeb-Edu streams, use a fresh destination. This downloads substantial data and requires network access. The holdout builder first replays the pilot validation prefixes, then excludes previous IDs when collecting fresh groups.

```bash
python3 -m pip install -e ".[paper]"
python3 -m experiments.data --root data
python3 -m experiments.holdout code
python3 -m experiments.holdout eng
```

Dataset ordering and software versions can change. The training command rejects a different training stream or validation pool. **A matching seed does not guarantee bit-identical random initialization across PyTorch builds.** During release validation, the original and exported implementations produced identical shared tensors on macOS with PyTorch 2.11.0, but the regenerated hashes differed from the archived GPU runs for all three seeds. Check the actual digests before treating a new run as a replay.

## Train or intervene on CUDA

Use an existing CUDA environment with bf16 PyTorch and Flash Linear Attention providing `fla.ops.kda.chunk_kda`. Install `flash-linear-attention` if needed. The launcher tests the kernel and its backward pass. These commands use the local GPU and never provision infrastructure.

```bash
for variant in baseline signed detached static convex nonnegative; do
  python3 -m experiments.train --variant "$variant" --seed 42 --train
done
python3 -m experiments.train --variant detached --seed 42 --snapshot 1220 --switch direction --train
```

Repeat the main arms with seeds 137 and 2026. Table 2 uses seeds 42 and 137 only. From either step 1220 or 5950 run `off` on Signed, or `on`, `direction` and `strength` on Detached. Each intervention runs 153 further updates. Compare with the uninterrupted arm at step 1373 or 6103. The direction control holds the ordinary activation-gradient norm fixed, while strength preserves the ordinary direction. Neither constrains the optimizer step.

This launcher consolidates the historical training sessions into a single path. Per-window validation scores are written to each run folder. The 200M endpoint weights are in `resume.pt`. The paper's historical runs, short continuations and earlier bundled checkpoints have separate provenance. See the [evidence index](../paper/README.md).

### What the launcher reproduces

The six main arms cover Table 1. The public launcher records packed scores at steps 1,220, 1,373, 2,441, 3,662, 4,882, 5,950 and 6,103. It also measures 4K prefix replacement at 1,220, 3,662 and 6,103. Some historical arms recorded only a subset. For Appendix B the optional variants `logn` and `signed_logn` select B13–B18. The exploratory `relu` control stops at 40M tokens on seeds 42 and 137. The earlier bundled scaling runs in Appendix A have archived results and checks only.

The historical pilot, continuation and third-seed environment records list PyTorch `2.8.0.dev20250319+cu128`, Flash Linear Attention and fla-core `0.6.1`, datasets `5.2.0`, tiktoken `0.14.0`, NumPy `2.1.2`, einops `0.8.2` and SciPy `1.17.1`. These versions describe the archived setup. They may require a separate CUDA environment.

If available, supply dataset commit IDs to `experiments.data` with `--code-revision` and `--eng-revision`. The holdout builder reuses the saved revisions. We do not have confirmed revisions for both original streams. By default the launcher requires the archived file hashes. For a separate replication, `--allow-different-data` accepts consistent local inputs and records their actual hashes and `paper_data_match` in the logs and checkpoints. Use a fresh output directory for each study.

### Restart and comparison checks

Use a complete checkpoint with model, optimizer and sampler state. Restart into a new directory so an interrupted run remains intact.

```bash
python3 -m experiments.train --variant signed --seed 42 \
  --resume runs/matched/B02/snapshot1220.pt --out runs/restart --train
```

The loader restores the saved initialization digest and warns if the current machine would initialize differently. It checks the arm, seed, data, configuration, sampler and regenerated batch history before continuing. Differences in kernels and arithmetic can still affect later updates. Weight-only files support evaluation only.

For switches, complete the uninterrupted parent first. The launcher reads its snapshot directly and checks the first forward loss, input hashes, learning rate and matched endpoint against the parent log. Switch directories contain diagnostic results. They never serve as main-arm restart points.

### Follow-up designs

These commands preview additional controls. Their outcomes are **not included in the paper**. Use `--train` in place of `--dry-run` to execute on a configured GPU.

```bash
python3 -m experiments.train --variant signed --seed 42 --full-schedule --out runs/cooldown --dry-run
python3 -m experiments.train --variant detached --seed 42 --initial-rule direction --dry-run
python3 -m experiments.train --variant signed --seed 137 --snapshot 5950 --switch per_head --dry-run
```

For a matched cooldown, apply `--full-schedule` to baseline, signed and detached through step 30,517. A complete 200M restart can also continue on this schedule. The options `direction`, `strength`, `per_head` and `per_token` support interventions from initialization on Detached or switches from either model, including seed 2026. Both grouped controls preserve the ordinary gradient norm within each example. `per_head` groups all positions and channels of one head. `per_token` groups all heads and channels at one position. Each group follows the direction of the full gradient.

### Score new checkpoints

First [export the reviewer workspace](../paper/README.md#audit-history). Inside that directory, point to the training output and choose a new result filename.

```bash
python3 -m paper.evaluate_checkpoint --checkpoint /path/to/runs/matched/D01/resume.pt \
  --pool /path/to/validation_only.npz --retrieval --out independent/D01.json
```

The [evaluation command](../paper/verification/evaluate_checkpoint.py) supports the main arms including Detached. It scores native and fixed scaling on the verified [validation-only pool](../paper/audits/revision-b028f95/README.md), plus four retrieval conditions. Either evaluation can run alone. Use `--sha256` for the expected uncompressed file digest. Compressed inputs require the zstd command. The new results are labeled independent and stored separately. The historical evaluators retain their own required hashes.
