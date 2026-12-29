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
