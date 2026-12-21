# `rung2_gpu/` — Cloud GPU Training, Evaluation, and Matched-Init Suites

GPU training and evaluation harness for the **AnchorKDA / AnchorGDN** paper ([`paper/anchor_kda.pdf`](../paper/anchor_kda.pdf)).

The [matched experiment](../paper/CONTINUATION_200M.md) uses [shared initialization and batch sampling](run_tier_b.py). Training used a 50/50 mixture of Python (`codeparrot/codeparrot-clean`) and English (`HuggingFaceFW/fineweb-edu`, `sample-10BT`), GPT-2 BPE, 1,024-token sequences, bf16 and Flash Linear Attention. The 200M study ran in eager mode and used the first 6,103 steps of a 30,517-step schedule. Earlier architecture comparisons used compilation where available.

See the [reproduction guide](../paper/README.md) for offline checks and external data requirements. The [training curves](../paper/figures/trajectory.png) can be rebuilt from [archived window scores](../paper/trajectory.json) without launching a GPU job.

## Key Scripts

| Script | Purpose | Committed Raw Log |
|---|---|---|
| [`run_stage2_ablation.py`](run_stage2_ablation.py) | 68M 40M-token stepwise ablation & 3-point LR sweep (A40) | [`stage2_ablation_results.json`](stage2_ablation_results.json), [`stage2_nohh_results.json`](stage2_nohh_results.json) |
| [`run_stage3_chinchilla.py`](run_stage3_chinchilla.py) | 68M 1.0B-token architecture comparison (2 seeds KDA/AnchorKDA, Qwen-GDN, Transformer++ NoPE; RTX 4090) | [`stage3_chinchilla_results.json`](stage3_chinchilla_results.json) |
| [`run_stage4_scaling.py`](run_stage4_scaling.py) | Three-scale study (`20M @ 300M`, `164M @ 1.5B`) + `68M` Plain-AdamW check (`80M`) | [`stage4_scaling_results.json`](stage4_scaling_results.json) |
| [`run_stage5_qwen_anchor.py`](run_stage5_qwen_anchor.py) | Cross-hybrid transfer (`AnchorGDN` on local `Qwen-GDN`, `1.0B` + matched `80M` pair) | [`stage5_qwen_anchor_results.json`](stage5_qwen_anchor_results.json) |
| [`continuation.py`](continuation.py) & [`option_b.py`](option_b.py) | 3-seed matched-init 68M 200M-token $v_0$ controls (`baseline`, `stopgrad`, `static`, `half_tanh`, `signed`), 40M ReLU check, and 5M-token branch switches | [`../paper/continuation_results.json`](../paper/continuation_results.json), [`../paper/option_b_results.json`](../paper/option_b_results.json) |
| [`gold_eval.py`](gold_eval.py) & [`eval_suite.py`](eval_suite.py) | Multi-horizon `1K–16K` Code/English `bpb`, LAMBADA, HellaSwag, two-shot NIAH, $S_3$ probe, and logical state accounting | — |
| [`peer_models.py`](peer_models.py) & [`triton_ops.py`](triton_ops.py) | Local `QwenGDNHybrid`, `AnchorGDNHybrid`, `TransformerPP`, and FLA Triton kernel wrappers | — |

## Quick Local Dry-Run & Verification (CPU)

```bash
# Dry-run checks (no GPU or cloud pod required)
python3 -m rung2_gpu.run_stage2_ablation --dry-run
python3 -m rung2_gpu.run_stage3_chinchilla --dry-run
python3 -m rung2_gpu.run_stage4_scaling --dry-run

# Verify all 18 paper tables, Figure 1 trajectories, Tier A arrays, and tests
bash scripts/verify_paper.sh
python3 -m pytest -q tests/
```

## Full GPU Reproduction Prerequisites

```bash
pip install -e ".[paper]"
pip install flash-linear-attention
```

Early Dec 2026 exploratory logs (`showdown_8l_cuda_results.json`, `plan1_58m_results.json`, `rematch_68m_results.json`) are retained for provenance; see [`lab/TIMELINE.md`](../lab/TIMELINE.md) for how those negative results shaped the final AnchorKDA design.
