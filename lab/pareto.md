# NewArchitectureOfAI — Pareto Leaderboard

_Auto-generated from `lab/ledger.jsonl` (1030 logged runs)._

| Rank | Tag | Model | Paradigm | Split | Overall | Coding | CompUse | Memory | Efficiency | Params | Lat(1024)/Lat(64) | State Growth |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gen2_nexus2_v3` | NEXUS-2 (Frame-Torus DeltaSlot + Adaptive-CTM + DG-Hopfield) | Generation 2: Unitary-State & Adaptive Synchronized Thought | dev | **0.8197** | 0.5447 | 1.0000 | 0.9731 | 0.7609 | 98,466 | 0.94x | 1.00x |
| 2 | `island_b_adaptive_ctm_v1` | Adaptive-CTM (Sync-Thought + DeltaSlot + DG-Hopfield) | Island B: Adaptive-Compute Continuous Thought Machine | dev | **0.7893** | 0.4180 | 1.0000 | 0.9704 | 0.7688 | 113,265 | 0.98x | 1.00x |
| 3 | `island_d_active_pred_v1` | IslandD-ActivePredEngine (PC+Surprise-Delta+CLS) | Island D: Active Predictive-Coding & Surprise-Driven Episodic Consolidation | dev | **0.7874** | 0.4069 | 1.0000 | 1.0000 | 0.7427 | 124,691 | 0.96x | 1.00x |
| 4 | `gen2_nexus_v1` | NEXUS-1 (Unitary-Torus ALU + Surprise-Delta + Adaptive-CTM + CLS) | Generation 2: Neural Executable Unitary-State & Synchronized-Thought Architecture | dev | **0.7766** | 0.4072 | 1.0000 | 0.9983 | 0.7008 | 151,584 | 0.91x | 1.00x |
| 5 | `gen2_nexus2_v2` | NEXUS-2 (Unitary-Torus DeltaSlot + Adaptive-CTM + DG-Hopfield) | Generation 2: Unitary-State & Adaptive Synchronized Thought | dev | **0.7745** | 0.4105 | 0.9389 | 0.9965 | 0.7520 | 97,698 | 0.91x | 1.00x |
| 6 | `island_a_hope_deltanet_v1` | HOPE-DeltaNet (Active Dual-Port Nested Fast-Weight Memory) | Island A: Nested Multi-Timescale Fast-Weight Memory | dev | **0.7705** | 0.3595 | 1.0000 | 0.9828 | 0.7397 | 206,690 | 0.91x | 1.00x |
| 7 | `island_c_dasm_torus_v1` | DASM (Complex-Torus Delta-Rule State-Machine) | Island C: Differentiable Addressable State-Machine | dev | **0.7339** | 0.4514 | 0.9606 | 0.9919 | 0.5317 | 132,795 | 2.09x | 1.00x |
| 8 | `baseline_jepa_v1` | JEPA-WorldModel (EMA-Latent) | Baseline: Latent-Predictive JEPA | dev | **0.5049** | 0.2076 | 1.0000 | 0.1950 | 0.6169 | 201,920 | 0.83x | 1.00x |
| 9 | `gen2_nexus2_v1` | NEXUS-2 (Unitary-Torus DeltaSlot + Adaptive-CTM + DG-Hopfield) | Generation 2: Unitary-State & Adaptive Synchronized Thought | dev | **0.4362** | 0.1906 | 0.5500 | 0.3614 | 0.6428 | 90,071 | 0.96x | 1.00x |
| 10 | `baseline_transformer_v1` | Transformer-LLM (RoPE+SwiGLU) | Baseline: Autoregressive LLM | dev | **0.3814** | 0.2520 | 0.8171 | 0.1395 | 0.3171 | 344,736 | 1.32x | 15.90x |
| 11 | `gen2_nexus2_sealed` | NEXUS-2 (Frame-Torus DeltaSlot + Adaptive-CTM + DG-Hopfield) | Generation 2: Unitary-State & Adaptive Synchronized Thought | SEALED | **0.8116** | 0.5180 | 1.0000 | 0.9756 | 0.7529 | 98,466 | 0.98x | 1.00x |
| 12 | `island_d_pred_sealed` | IslandD-ActivePredEngine (PC+Surprise-Delta+CLS) | Island D: Active Predictive-Coding & Surprise-Driven Episodic Consolidation | SEALED | **0.7979** | 0.4162 | 1.0000 | 1.0000 | 0.7754 | 124,691 | 0.90x | 1.00x |
| 13 | `island_b_ctm_sealed` | Adaptive-CTM (Sync-Thought + DeltaSlot + DG-Hopfield) | Island B: Adaptive-Compute Continuous Thought Machine | SEALED | **0.7924** | 0.4184 | 1.0000 | 0.9749 | 0.7764 | 113,265 | 0.95x | 1.00x |
| 14 | `baseline_jepa_sealed` | JEPA-WorldModel (EMA-Latent) | Baseline: Latent-Predictive JEPA | SEALED | **0.5067** | 0.2349 | 1.0000 | 0.1820 | 0.6100 | 201,920 | 0.96x | 1.00x |
| 15 | `baseline_gated_deltanet_2026_sealed` | Gated-DeltaNet-2026 (Chunkwise WY + LoRA-CL) | Strong 2026 Baseline: SOTA O(1) Linear-Attention DeltaNet | SEALED | **0.3803** | 0.1001 | 0.8079 | 0.0853 | 0.5279 | 243,936 | 1.01x | 1.00x |
| 16 | `baseline_transformer_sealed` | Transformer-LLM (RoPE+SwiGLU) | Baseline: Autoregressive LLM | SEALED | **0.3627** | 0.1352 | 0.8283 | 0.1201 | 0.3670 | 344,736 | 1.17x | 15.90x |
| 17 | `baseline_transformer_2026_sealed` | Transformer-2026 (NoPE+QKNorm+Conv+LoRA-CL) | Strong 2026 Baseline: Length-Extrapolating Transformer + LoRA | SEALED | **0.3109** | 0.2692 | 0.5431 | 0.1170 | 0.3142 | 345,264 | 1.31x | 15.82x |

## Detailed Sub-Metrics

| Tag | Exec(In) | Exec(OOD) | BugPatch | OS(In) | OS(OOD) | Rec(64→1024) | CL-HMean | TTA(Ep5) | SampleEff(20%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gen2_nexus2_v3` | 0.695 | 0.402 | 0.438 | 1.000 | 1.000 | 0.97→0.93 | 0.992 | 0.979 | 0.590 |
| `island_b_adaptive_ctm_v1` | 0.496 | 0.254 | 0.438 | 1.000 | 1.000 | 0.97→0.93 | 1.000 | 0.969 | 0.663 |
| `island_d_active_pred_v1` | 0.465 | 0.273 | 0.431 | 1.000 | 1.000 | 1.00→1.00 | 1.000 | 1.000 | 0.576 |
| `gen2_nexus_v1` | 0.480 | 0.254 | 0.425 | 1.000 | 1.000 | 1.00→1.00 | 0.995 | 1.000 | 0.499 |
| `gen2_nexus2_v2` | 0.488 | 0.238 | 0.438 | 1.000 | 0.875 | 1.00→0.98 | 1.000 | 1.000 | 0.547 |
| `island_a_hope_deltanet_v1` | 0.398 | 0.203 | 0.431 | 1.000 | 1.000 | 1.00→0.93 | 0.992 | 1.000 | 0.590 |
| `island_c_dasm_torus_v1` | 0.578 | 0.277 | 0.406 | 1.000 | 0.912 | 1.00→1.00 | 0.977 | 1.000 | 0.313 |
| `baseline_jepa_v1` | 0.246 | 0.125 | 0.219 | 1.000 | 1.000 | 0.28→0.15 | 0.222 | 0.177 | 0.114 |
| `gen2_nexus2_v1` | 0.277 | 0.113 | 0.125 | 1.000 | 0.000 | 0.09→0.06 | 0.919 | 0.052 | 0.175 |
| `baseline_transformer_v1` | 0.231 | 0.113 | 0.400 | 1.000 | 0.600 | 0.32→0.09 | 0.039 | 0.240 | 0.117 |
| `gen2_nexus2_sealed` | 0.625 | 0.332 | 0.512 | 1.000 | 1.000 | 0.98→0.93 | 0.998 | 0.990 | 0.567 |
| `island_d_pred_sealed` | 0.527 | 0.168 | 0.456 | 1.000 | 1.000 | 1.00→1.00 | 1.000 | 1.000 | 0.676 |
| `island_b_ctm_sealed` | 0.488 | 0.180 | 0.512 | 1.000 | 1.000 | 0.97→0.93 | 1.000 | 0.979 | 0.690 |
| `baseline_jepa_sealed` | 0.144 | 0.109 | 0.475 | 1.000 | 1.000 | 0.31→0.13 | 0.190 | 0.177 | 0.088 |
| `baseline_gated_deltanet_2026_sealed` | 0.051 | 0.039 | 0.225 | 1.000 | 0.575 | 0.06→0.07 | 0.117 | 0.073 | 0.094 |
| `baseline_transformer_sealed` | 0.148 | 0.086 | 0.156 | 1.000 | 0.625 | 0.35→0.08 | 0.068 | 0.146 | 0.178 |
| `baseline_transformer_2026_sealed` | 0.191 | 0.117 | 0.512 | 0.988 | 0.000 | 0.19→0.07 | 0.094 | 0.156 | 0.065 |

## Rung 2 checkpoint studies

These evaluations use separate language-model metrics and have no Rung 0 rank.

| Tag | Device | Evaluation | Results |
|---|---|---|---|
| `tier_b_dry_init_guard` | CPU | Synthetic preflight stopped at B19 on beta-bias mismatch | [Results](../rung2_gpu/TIER_B.md) |
| `tier_b_dry_matched` | CPU | 20 synthetic configurations passed shared-weight and prefix checks | [Results](../rung2_gpu/TIER_B.md) |
| `tier_a_geometry_check` | MPS | Joint energy and cross term, eight calibration spans per model | [Results](../paper/geometry_check.json) |
| `tier_a_secure_rerun` | RTX 4090 Secure | FP32 checkpoint suite with 316 span arrays and four full LAMBADA vectors | [Results](../paper/tier_a_results.json) |
| `tier_a_equal_scaling` | CPU | Paired bootstrap on common fixed Log-N and slope controls | [Results](../paper/paired_controls.json) |
| `preflight_slices` | CPU | LAMBADA repeat strata, matched answers, packed boundary exposure and paired variance | [Results](../paper/preflight_slices.json) |
| `preflight_swap` | MPS | Frequency-preserving word swaps on 128 LAMBADA prompts with both checkpoint pairs | [Results](../paper/preflight_swap.json) |
| `preflight_gates` | MPS | Replayed gate sign and magnitude separately in three frozen models | [Results](../paper/preflight_gates.json) |
| `preflight_gradient` | CPU | Direct and ordinary activation gradients on the two frozen AnchorKDA checkpoints | [Results](../paper/preflight_gradient.json) |
| `preflight_prefix_interrupted` | MPS | Initial 4K prefix intervention interrupted before results were saved | [Results](../paper/PREFLIGHT.md) |
| `preflight_prefix` | MPS | 68M real and exchanged 4K prefixes versus 1K on 26 complete documents | [Results](../paper/preflight_prefix.json) |
| `pilot40_dry` | CPU | Eight miniature matched runs with a two-step limit | [Results](../rung2_gpu/TIER_B.md) |
| `pilot40_restart` | CPU | Exact restart and detached gradient checks, including rerun after fixing a string comparison in test code | [Results](../tests/test_tier_b_pilot.py) |
| `pilot40_B01` | RTX 4090 Secure | base seed 42, 40M, packed development 1.16274 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_B02` | RTX 4090 Secure | signed seed 42, 40M, packed development 1.14661 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_B07` | RTX 4090 Secure | static seed 42, 40M, packed development 1.15481 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_D01` | RTX 4090 Secure | detached seed 42, 40M, packed development 1.15797 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_B03` | RTX 4090 Secure | base seed 137, 40M, packed development 1.16296 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_B04` | RTX 4090 Secure | signed seed 137, 40M, packed development 1.14695 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_B08` | RTX 4090 Secure | static seed 137, 40M, packed development 1.16173 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_D02` | RTX 4090 Secure | detached seed 137, 40M, packed development 1.15874 bpb | [Results](../paper/PILOT_40M.md) |
| `pilot40_overhead` | RTX 4090 Secure | Setup, evaluation and transfer overhead outside timed prefixes, termination verified | [Results](../paper/pilot_results.json) |
| `continuation_fresh_data` | CPU | Fresh code and English validation groups, hashed pilot stream replay and target exposure counts | [Results](../paper/CONTINUATION_200M.md) |
| `continuation_probe_guard` | CPU | Cross-platform regenerated initialization mismatch caught before scoring | [Results](../paper/CONTINUATION_200M.md) |
| `continuation_gradient_update` | CPU | First KDA QKV perturbations after saved Muon momentum, four pilot models and eight windows | [Results](../paper/gradient_update_probe.json) |
| `continuation_clipping` | CPU | Verified clipping windows for all eight pilot trajectories | [Results](../paper/CONTINUATION_200M.md) |
| `continuation_dry` | CPU | Local branch independence, norm routing, donor and gate checks | [Results](../tests/test_continuation.py) |
| `continuation_B01` | RTX 4090 Secure | B01 base seed 42 at 200M, 1.010690 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_B02` | RTX 4090 Secure | B02 signed seed 42 at 200M, 0.995415 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_B03` | RTX 4090 Secure | B03 base seed 137 at 200M, 1.011853 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_B04` | RTX 4090 Secure | B04 signed seed 137 at 200M, 0.997345 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_B07` | RTX 4090 Secure | B07 static seed 42 at 200M, 1.002081 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_B08` | RTX 4090 Secure | B08 static seed 137 at 200M, 1.002238 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_D01` | RTX 4090 Secure | D01 detached seed 42 at 200M, 1.011882 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_D02` | RTX 4090 Secure | D02 detached seed 137 at 200M, 1.012404 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_direction_D01` | RTX 4090 Secure | D01 detached seed 42 direction from step 1220, paired change -0.002497 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_direction_D02` | RTX 4090 Secure | D02 detached seed 137 direction from step 1220, paired change -0.002953 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_off_B02` | RTX 4090 Secure | B02 signed seed 42 off from step 1220, paired change +0.002792 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_off_B04` | RTX 4090 Secure | B04 signed seed 137 off from step 1220, paired change +0.001874 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_on_D01` | RTX 4090 Secure | D01 detached seed 42 on from step 1220, paired change -0.002206 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_on_D02` | RTX 4090 Secure | D02 detached seed 137 on from step 1220, paired change -0.002712 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_strength_D01` | RTX 4090 Secure | D01 detached seed 42 strength from step 1220, paired change +0.000481 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_1220_strength_D02` | RTX 4090 Secure | D02 detached seed 137 strength from step 1220, paired change +0.000376 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_direction_D01` | RTX 4090 Secure | D01 detached seed 42 direction from step 5950, paired change -0.001899 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_direction_D02` | RTX 4090 Secure | D02 detached seed 137 direction from step 5950, paired change -0.001235 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_off_B02` | RTX 4090 Secure | B02 signed seed 42 off from step 5950, paired change +0.000669 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_off_B04` | RTX 4090 Secure | B04 signed seed 137 off from step 5950, paired change +0.000916 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_on_D01` | RTX 4090 Secure | D01 detached seed 42 on from step 5950, paired change -0.001847 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_on_D02` | RTX 4090 Secure | D02 detached seed 137 on from step 5950, paired change -0.001028 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_strength_D01` | RTX 4090 Secure | D01 detached seed 42 strength from step 5950, paired change +0.000284 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation_switch_5950_strength_D02` | RTX 4090 Secure | D02 detached seed 137 strength from step 5950, paired change +0.000074 bpb | [Results](../paper/RESULTS_200M.md) |
| `continuation200_overhead` | RTX 4090 Secure | Initialization, data transfer, evaluation and remaining overhead, termination verified | [Results](../paper/RESULTS_200M.md) |
| `transfer_smoke_transformer_42_base` | Mac CPU | smoke, AdamW transformer 42 base, steps 1–12, 6.617836 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_smoke_transformer_42_backward` | Mac CPU | smoke, AdamW transformer 42 backward, steps 1–12, 6.617832 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_smoke_gdn_42_base` | Mac CPU | smoke, AdamW gdn 42 base, steps 1–12, 6.549219 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_smoke_gdn_42_backward` | Mac CPU | smoke, AdamW gdn 42 backward, steps 1–12, 6.545273 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_base` | Mac CPU | transfer, AdamW transformer 42 base, steps 1–288, 4.023609 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_backward` | Mac CPU | transfer, AdamW transformer 42 backward, steps 1–288, 4.041194 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_signed` | Mac CPU | transfer, AdamW transformer 42 signed, steps 1–288, 4.032940 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_detached` | Mac CPU | transfer, AdamW transformer 42 detached, steps 1–288, 4.034680 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_half_tanh` | Mac CPU | transfer, AdamW transformer 42 half_tanh, steps 1–288, 4.037534 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_restore` | Mac CPU | transfer, AdamW transformer 42 restore, steps 193–288, 4.034021 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_direction` | Mac CPU | transfer, AdamW transformer 42 direction, steps 193–288, 4.034066 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_42_strength` | Mac CPU | transfer, AdamW transformer 42 strength, steps 193–288, 4.034639 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_base` | Mac CPU | transfer, AdamW gdn 42 base, steps 1–288, 3.459017 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_backward` | Mac CPU | transfer, AdamW gdn 42 backward, steps 1–288, 3.427259 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_signed` | Mac CPU | transfer, AdamW gdn 42 signed, steps 1–288, 3.441671 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_detached` | Mac CPU | transfer, AdamW gdn 42 detached, steps 1–288, 3.442290 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_half_tanh` | Mac CPU | transfer, AdamW gdn 42 half_tanh, steps 1–288, 3.440191 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_restore` | Mac CPU | transfer, AdamW gdn 42 restore, steps 193–288, 3.440874 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_direction` | Mac CPU | transfer, AdamW gdn 42 direction, steps 193–288, 3.441320 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_42_strength` | Mac CPU | transfer, AdamW gdn 42 strength, steps 193–288, 3.444930 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_base` | Mac CPU | transfer, AdamW transformer 137 base, steps 1–288, 4.012325 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_backward` | Mac CPU | transfer, AdamW transformer 137 backward, steps 1–288, 4.016448 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_signed` | Mac CPU | transfer, AdamW transformer 137 signed, steps 1–288, 4.012829 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_detached` | Mac CPU | transfer, AdamW transformer 137 detached, steps 1–288, 4.014897 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_half_tanh` | Mac CPU | transfer, AdamW transformer 137 half_tanh, steps 1–288, 4.008887 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_restore` | Mac CPU | transfer, AdamW transformer 137 restore, steps 193–288, 4.015081 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_direction` | Mac CPU | transfer, AdamW transformer 137 direction, steps 193–288, 4.015028 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_137_strength` | Mac CPU | transfer, AdamW transformer 137 strength, steps 193–288, 4.014977 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_base` | Mac CPU | transfer, AdamW gdn 137 base, steps 1–288, 3.427227 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_backward` | Mac CPU | transfer, AdamW gdn 137 backward, steps 1–288, 3.433046 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_signed` | Mac CPU | transfer, AdamW gdn 137 signed, steps 1–288, 3.423116 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_detached` | Mac CPU | transfer, AdamW gdn 137 detached, steps 1–288, 3.439038 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_half_tanh` | Mac CPU | transfer, AdamW gdn 137 half_tanh, steps 1–288, 3.435430 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_restore` | Mac CPU | transfer, AdamW gdn 137 restore, steps 193–288, 3.427230 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_direction` | Mac CPU | transfer, AdamW gdn 137 direction, steps 193–288, 3.428691 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_137_strength` | Mac CPU | transfer, AdamW gdn 137 strength, steps 193–288, 3.430151 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_base` | Mac CPU | transfer, AdamW transformer 2026 base, steps 1–288, 4.075992 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_backward` | Mac CPU | transfer, AdamW transformer 2026 backward, steps 1–288, 4.080592 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_signed` | Mac CPU | transfer, AdamW transformer 2026 signed, steps 1–288, 4.078235 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_detached` | Mac CPU | transfer, AdamW transformer 2026 detached, steps 1–288, 4.107832 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_half_tanh` | Mac CPU | transfer, AdamW transformer 2026 half_tanh, steps 1–288, 4.086411 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_restore` | Mac CPU | transfer, AdamW transformer 2026 restore, steps 193–288, 4.107665 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_direction` | Mac CPU | transfer, AdamW transformer 2026 direction, steps 193–288, 4.107507 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_transformer_2026_strength` | Mac CPU | transfer, AdamW transformer 2026 strength, steps 193–288, 4.108042 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_base` | Mac CPU | transfer, AdamW gdn 2026 base, steps 1–288, 3.413991 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_backward` | Mac CPU | transfer, AdamW gdn 2026 backward, steps 1–288, 3.421634 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_signed` | Mac CPU | transfer, AdamW gdn 2026 signed, steps 1–288, 3.431226 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_detached` | Mac CPU | transfer, AdamW gdn 2026 detached, steps 1–288, 3.412760 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_half_tanh` | Mac CPU | transfer, AdamW gdn 2026 half_tanh, steps 1–288, 3.430534 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_restore` | Mac CPU | transfer, AdamW gdn 2026 restore, steps 193–288, 3.413496 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_direction` | Mac CPU | transfer, AdamW gdn 2026 direction, steps 193–288, 3.414549 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_AdamW_gdn_2026_strength` | Mac CPU | transfer, AdamW gdn 2026 strength, steps 193–288, 3.409520 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_42_base` | Mac CPU | transfer, MuonAdamW transformer 42 base, steps 1–288, 3.871830 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_42_signed` | Mac CPU | transfer, MuonAdamW transformer 42 signed, steps 1–288, 3.873884 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_42_detached` | Mac CPU | transfer, MuonAdamW transformer 42 detached, steps 1–288, 3.870661 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_42_restore` | Mac CPU | transfer, MuonAdamW transformer 42 restore, steps 193–288, 3.870548 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_42_direction` | Mac CPU | transfer, MuonAdamW transformer 42 direction, steps 193–288, 3.870565 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_42_strength` | Mac CPU | transfer, MuonAdamW transformer 42 strength, steps 193–288, 3.870646 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_42_backward` | Mac CPU | follow-up, MuonAdamW transformer 42 backward, steps 1–288, 3.871287 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_42_base` | Mac CPU | transfer, MuonAdamW gdn 42 base, steps 1–288, 3.371618 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_42_signed` | Mac CPU | transfer, MuonAdamW gdn 42 signed, steps 1–288, 3.366967 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_42_detached` | Mac CPU | transfer, MuonAdamW gdn 42 detached, steps 1–288, 3.354922 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_42_restore` | Mac CPU | transfer, MuonAdamW gdn 42 restore, steps 193–288, 3.355530 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_42_direction` | Mac CPU | transfer, MuonAdamW gdn 42 direction, steps 193–288, 3.347230 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_42_strength` | Mac CPU | transfer, MuonAdamW gdn 42 strength, steps 193–288, 3.354700 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_42_backward` | Mac CPU | follow-up, MuonAdamW gdn 42 backward, steps 1–288, 3.370595 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_137_base` | Mac CPU | transfer, MuonAdamW transformer 137 base, steps 1–288, 3.876474 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_137_signed` | Mac CPU | transfer, MuonAdamW transformer 137 signed, steps 1–288, 3.881260 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_137_detached` | Mac CPU | transfer, MuonAdamW transformer 137 detached, steps 1–288, 3.874424 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_137_restore` | Mac CPU | transfer, MuonAdamW transformer 137 restore, steps 193–288, 3.874573 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_137_direction` | Mac CPU | transfer, MuonAdamW transformer 137 direction, steps 193–288, 3.874578 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_137_strength` | Mac CPU | transfer, MuonAdamW transformer 137 strength, steps 193–288, 3.874419 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_137_backward` | Mac CPU | follow-up, MuonAdamW transformer 137 backward, steps 1–288, 3.875068 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_137_base` | Mac CPU | transfer, MuonAdamW gdn 137 base, steps 1–288, 3.392199 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_137_signed` | Mac CPU | transfer, MuonAdamW gdn 137 signed, steps 1–288, 3.382007 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_137_detached` | Mac CPU | transfer, MuonAdamW gdn 137 detached, steps 1–288, 3.365423 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_137_restore` | Mac CPU | transfer, MuonAdamW gdn 137 restore, steps 193–288, 3.362612 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_137_direction` | Mac CPU | transfer, MuonAdamW gdn 137 direction, steps 193–288, 3.359472 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_137_strength` | Mac CPU | transfer, MuonAdamW gdn 137 strength, steps 193–288, 3.357321 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_137_backward` | Mac CPU | follow-up, MuonAdamW gdn 137 backward, steps 1–288, 3.399203 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_2026_base` | Mac CPU | transfer, MuonAdamW transformer 2026 base, steps 1–288, 3.891003 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_2026_signed` | Mac CPU | transfer, MuonAdamW transformer 2026 signed, steps 1–288, 3.889642 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_2026_detached` | Mac CPU | transfer, MuonAdamW transformer 2026 detached, steps 1–288, 3.888704 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_2026_restore` | Mac CPU | transfer, MuonAdamW transformer 2026 restore, steps 193–288, 3.888619 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_2026_direction` | Mac CPU | transfer, MuonAdamW transformer 2026 direction, steps 193–288, 3.888608 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_2026_strength` | Mac CPU | transfer, MuonAdamW transformer 2026 strength, steps 193–288, 3.888716 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_transformer_2026_backward` | Mac CPU | follow-up, MuonAdamW transformer 2026 backward, steps 1–288, 3.891137 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_2026_base` | Mac CPU | transfer, MuonAdamW gdn 2026 base, steps 1–288, 3.327150 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_2026_signed` | Mac CPU | transfer, MuonAdamW gdn 2026 signed, steps 1–288, 3.345323 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_2026_detached` | Mac CPU | transfer, MuonAdamW gdn 2026 detached, steps 1–288, 3.335880 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_2026_restore` | Mac CPU | transfer, MuonAdamW gdn 2026 restore, steps 193–288, 3.338567 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_2026_direction` | Mac CPU | transfer, MuonAdamW gdn 2026 direction, steps 193–288, 3.332036 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_2026_strength` | Mac CPU | transfer, MuonAdamW gdn 2026 strength, steps 193–288, 3.333064 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `transfer_MuonAdamW_gdn_2026_backward` | Mac CPU | follow-up, MuonAdamW gdn 2026 backward, steps 1–288, 3.352637 bpb | [Results](../paper/archive_probes/TRANSFER_RESULTS.md) |
| `gdn_timing_71_base` | Mac CPU | GDN Muon+AdamW 71 base, updates 1–360, 3.238196 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_detached` | Mac CPU | GDN Muon+AdamW 71 detached, updates 1–360, 3.215724 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_signed` | Mac CPU | GDN Muon+AdamW 71 signed, updates 1–360, 3.216267 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_direction` | Mac CPU | GDN Muon+AdamW 71 direction, updates 1–360, 3.233893 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_early_direction` | Mac CPU | GDN Muon+AdamW 71 early_direction, updates 1–360, 3.226200 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_adaptive` | Mac CPU | GDN Muon+AdamW 71 adaptive, updates 1–360, 3.236767 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_late_full` | Mac CPU | GDN Muon+AdamW 71 late_full, updates 241–360, 3.220815 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_late_direction` | Mac CPU | GDN Muon+AdamW 71 late_direction, updates 241–360, 3.209325 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_71_late_strength` | Mac CPU | GDN Muon+AdamW 71 late_strength, updates 241–360, 3.214554 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_base` | Mac CPU | GDN Muon+AdamW 223 base, updates 1–360, 3.279653 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_detached` | Mac CPU | GDN Muon+AdamW 223 detached, updates 1–360, 3.270290 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_signed` | Mac CPU | GDN Muon+AdamW 223 signed, updates 1–360, 3.284232 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_direction` | Mac CPU | GDN Muon+AdamW 223 direction, updates 1–360, 3.276426 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_early_direction` | Mac CPU | GDN Muon+AdamW 223 early_direction, updates 1–360, 3.278674 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_adaptive` | Mac CPU | GDN Muon+AdamW 223 adaptive, updates 1–360, 3.280216 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_late_full` | Mac CPU | GDN Muon+AdamW 223 late_full, updates 241–360, 3.278329 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_late_direction` | Mac CPU | GDN Muon+AdamW 223 late_direction, updates 241–360, 3.276914 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_223_late_strength` | Mac CPU | GDN Muon+AdamW 223 late_strength, updates 241–360, 3.273953 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_base` | Mac CPU | GDN Muon+AdamW 419 base, updates 1–360, 3.274193 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_detached` | Mac CPU | GDN Muon+AdamW 419 detached, updates 1–360, 3.266016 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_signed` | Mac CPU | GDN Muon+AdamW 419 signed, updates 1–360, 3.266484 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_direction` | Mac CPU | GDN Muon+AdamW 419 direction, updates 1–360, 3.274243 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_early_direction` | Mac CPU | GDN Muon+AdamW 419 early_direction, updates 1–360, 3.275558 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_adaptive` | Mac CPU | GDN Muon+AdamW 419 adaptive, updates 1–360, 3.286097 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_late_full` | Mac CPU | GDN Muon+AdamW 419 late_full, updates 241–360, 3.258709 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_late_direction` | Mac CPU | GDN Muon+AdamW 419 late_direction, updates 241–360, 3.268107 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_419_late_strength` | Mac CPU | GDN Muon+AdamW 419 late_strength, updates 241–360, 3.261846 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_base` | Mac CPU | GDN Muon+AdamW 683 base, updates 1–360, 3.247657 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_detached` | Mac CPU | GDN Muon+AdamW 683 detached, updates 1–360, 3.243076 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_signed` | Mac CPU | GDN Muon+AdamW 683 signed, updates 1–360, 3.254957 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_direction` | Mac CPU | GDN Muon+AdamW 683 direction, updates 1–360, 3.240491 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_early_direction` | Mac CPU | GDN Muon+AdamW 683 early_direction, updates 1–360, 3.233374 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_adaptive` | Mac CPU | GDN Muon+AdamW 683 adaptive, updates 1–360, 3.264991 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_late_full` | Mac CPU | GDN Muon+AdamW 683 late_full, updates 241–360, 3.246643 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_late_direction` | Mac CPU | GDN Muon+AdamW 683 late_direction, updates 241–360, 3.240210 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_683_late_strength` | Mac CPU | GDN Muon+AdamW 683 late_strength, updates 241–360, 3.249992 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_base` | Mac CPU | GDN Muon+AdamW 919 base, updates 1–360, 3.236119 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_detached` | Mac CPU | GDN Muon+AdamW 919 detached, updates 1–360, 3.223003 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_signed` | Mac CPU | GDN Muon+AdamW 919 signed, updates 1–360, 3.239518 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_direction` | Mac CPU | GDN Muon+AdamW 919 direction, updates 1–360, 3.219432 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_early_direction` | Mac CPU | GDN Muon+AdamW 919 early_direction, updates 1–360, 3.227787 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_adaptive` | Mac CPU | GDN Muon+AdamW 919 adaptive, updates 1–360, 3.231600 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_late_full` | Mac CPU | GDN Muon+AdamW 919 late_full, updates 241–360, 3.217505 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_late_direction` | Mac CPU | GDN Muon+AdamW 919 late_direction, updates 241–360, 3.219082 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_919_late_strength` | Mac CPU | GDN Muon+AdamW 919 late_strength, updates 241–360, 3.220187 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_base` | Mac CPU | GDN Muon+AdamW 1237 base, updates 1–360, 3.253532 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_detached` | Mac CPU | GDN Muon+AdamW 1237 detached, updates 1–360, 3.262734 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_signed` | Mac CPU | GDN Muon+AdamW 1237 signed, updates 1–360, 3.253926 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_direction` | Mac CPU | GDN Muon+AdamW 1237 direction, updates 1–360, 3.248190 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_early_direction` | Mac CPU | GDN Muon+AdamW 1237 early_direction, updates 1–360, 3.255914 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_adaptive` | Mac CPU | GDN Muon+AdamW 1237 adaptive, updates 1–360, 3.270395 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_late_full` | Mac CPU | GDN Muon+AdamW 1237 late_full, updates 241–360, 3.261090 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_late_direction` | Mac CPU | GDN Muon+AdamW 1237 late_direction, updates 241–360, 3.272428 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `gdn_timing_1237_late_strength` | Mac CPU | GDN Muon+AdamW 1237 late_strength, updates 241–360, 3.260364 bpb | [Results](../paper/archive_probes/TIMING_RESULTS.md) |
| `decay_103_scalar_detached` | Mac CPU | scalar decay 103 detached, updates 1–240, 3.618877 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_scalar_signed` | Mac CPU | scalar decay 103 signed, updates 1–240, 3.641105 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_scalar_late_full` | Mac CPU | scalar decay 103 late_full, updates 161–240, 3.612662 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_scalar_late_direction` | Mac CPU | scalar decay 103 late_direction, updates 161–240, 3.610972 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_scalar_late_strength` | Mac CPU | scalar decay 103 late_strength, updates 161–240, 3.617969 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_channel_detached` | Mac CPU | channel decay 103 detached, updates 1–240, 3.657755 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_channel_signed` | Mac CPU | channel decay 103 signed, updates 1–240, 3.624279 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_channel_late_full` | Mac CPU | channel decay 103 late_full, updates 161–240, 3.654436 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_channel_late_direction` | Mac CPU | channel decay 103 late_direction, updates 161–240, 3.658938 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_103_channel_late_strength` | Mac CPU | channel decay 103 late_strength, updates 161–240, 3.659483 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_scalar_detached` | Mac CPU | scalar decay 281 detached, updates 1–240, 3.624456 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_scalar_signed` | Mac CPU | scalar decay 281 signed, updates 1–240, 3.643902 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_scalar_late_full` | Mac CPU | scalar decay 281 late_full, updates 161–240, 3.626750 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_scalar_late_direction` | Mac CPU | scalar decay 281 late_direction, updates 161–240, 3.623981 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_scalar_late_strength` | Mac CPU | scalar decay 281 late_strength, updates 161–240, 3.624116 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_channel_detached` | Mac CPU | channel decay 281 detached, updates 1–240, 3.653700 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_channel_signed` | Mac CPU | channel decay 281 signed, updates 1–240, 3.669066 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_channel_late_full` | Mac CPU | channel decay 281 late_full, updates 161–240, 3.644875 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_channel_late_direction` | Mac CPU | channel decay 281 late_direction, updates 161–240, 3.650345 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_281_channel_late_strength` | Mac CPU | channel decay 281 late_strength, updates 161–240, 3.646941 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_scalar_detached` | Mac CPU | scalar decay 509 detached, updates 1–240, 3.638903 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_scalar_signed` | Mac CPU | scalar decay 509 signed, updates 1–240, 3.643892 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_scalar_late_full` | Mac CPU | scalar decay 509 late_full, updates 161–240, 3.644675 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_scalar_late_direction` | Mac CPU | scalar decay 509 late_direction, updates 161–240, 3.638423 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_scalar_late_strength` | Mac CPU | scalar decay 509 late_strength, updates 161–240, 3.642282 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_channel_detached` | Mac CPU | channel decay 509 detached, updates 1–240, 3.616528 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_channel_signed` | Mac CPU | channel decay 509 signed, updates 1–240, 3.634471 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_channel_late_full` | Mac CPU | channel decay 509 late_full, updates 161–240, 3.630439 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_channel_late_direction` | Mac CPU | channel decay 509 late_direction, updates 161–240, 3.617935 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_509_channel_late_strength` | Mac CPU | channel decay 509 late_strength, updates 161–240, 3.617417 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_scalar_detached` | Mac CPU | scalar decay 761 detached, updates 1–240, 3.613977 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_scalar_signed` | Mac CPU | scalar decay 761 signed, updates 1–240, 3.623732 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_scalar_late_full` | Mac CPU | scalar decay 761 late_full, updates 161–240, 3.608108 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_scalar_late_direction` | Mac CPU | scalar decay 761 late_direction, updates 161–240, 3.606722 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_scalar_late_strength` | Mac CPU | scalar decay 761 late_strength, updates 161–240, 3.606354 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_channel_detached` | Mac CPU | channel decay 761 detached, updates 1–240, 3.614758 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_channel_signed` | Mac CPU | channel decay 761 signed, updates 1–240, 3.582102 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_channel_late_full` | Mac CPU | channel decay 761 late_full, updates 161–240, 3.614834 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_channel_late_direction` | Mac CPU | channel decay 761 late_direction, updates 161–240, 3.612834 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_761_channel_late_strength` | Mac CPU | channel decay 761 late_strength, updates 161–240, 3.609578 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_scalar_detached` | Mac CPU | scalar decay 997 detached, updates 1–240, 3.611219 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_scalar_signed` | Mac CPU | scalar decay 997 signed, updates 1–240, 3.619646 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_scalar_late_full` | Mac CPU | scalar decay 997 late_full, updates 161–240, 3.611253 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_scalar_late_direction` | Mac CPU | scalar decay 997 late_direction, updates 161–240, 3.610248 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_scalar_late_strength` | Mac CPU | scalar decay 997 late_strength, updates 161–240, 3.607338 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_channel_detached` | Mac CPU | channel decay 997 detached, updates 1–240, 3.587342 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_channel_signed` | Mac CPU | channel decay 997 signed, updates 1–240, 3.598037 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_channel_late_full` | Mac CPU | channel decay 997 late_full, updates 161–240, 3.592544 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_channel_late_direction` | Mac CPU | channel decay 997 late_direction, updates 161–240, 3.591241 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_997_channel_late_strength` | Mac CPU | channel decay 997 late_strength, updates 161–240, 3.588298 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_scalar_detached` | Mac CPU | scalar decay 1429 detached, updates 1–240, 3.602153 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_scalar_signed` | Mac CPU | scalar decay 1429 signed, updates 1–240, 3.633953 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_scalar_late_full` | Mac CPU | scalar decay 1429 late_full, updates 161–240, 3.600595 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_scalar_late_direction` | Mac CPU | scalar decay 1429 late_direction, updates 161–240, 3.609847 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_scalar_late_strength` | Mac CPU | scalar decay 1429 late_strength, updates 161–240, 3.603372 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_channel_detached` | Mac CPU | channel decay 1429 detached, updates 1–240, 3.643857 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_channel_signed` | Mac CPU | channel decay 1429 signed, updates 1–240, 3.629953 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_channel_late_full` | Mac CPU | channel decay 1429 late_full, updates 161–240, 3.639720 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_channel_late_direction` | Mac CPU | channel decay 1429 late_direction, updates 161–240, 3.639560 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `decay_1429_channel_late_strength` | Mac CPU | channel decay 1429 late_strength, updates 161–240, 3.647104 bpb | [Results](../paper/archive_probes/DECAY_RESULTS.md) |
| `clip_invalid_157_base_clip` | Mac CPU | Excluded base_clip after initialization mismatch across arms | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_invalid_157_base_free` | Mac CPU | Excluded base_free after initialization mismatch across arms | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_invalid_157_detached_clip` | Mac CPU | Excluded detached_clip after initialization mismatch across arms | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_replay_593_base_clip` | Mac CPU | Interrupted pair replayed to rebuild update vectors. Saved clipped trace matched exactly. | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_invalid_307_base_clip` | Mac CPU | Excluded base_clip after initialization mismatch across arms | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_invalid_307_base_free` | Mac CPU | Excluded base_free after initialization mismatch across arms | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_invalid_307_detached_clip` | Mac CPU | Excluded detached_clip after initialization mismatch across arms | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_replay_827_base_clip` | Mac CPU | Interrupted pair replayed to rebuild update vectors. Saved clipped trace matched exactly. | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_157_base_clip` | Mac CPU | Scalar base / clip, 3.648649 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_157_base_free` | Mac CPU | Scalar base / free, 3.654293 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_157_detached_clip` | Mac CPU | Scalar detached / clip, 3.615562 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_157_detached_free` | Mac CPU | Scalar detached / free, 3.648445 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_157_signed_clip` | Mac CPU | Scalar signed / clip, 3.612340 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_157_signed_free` | Mac CPU | Scalar signed / free, 3.681832 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_593_base_clip` | Mac CPU | Scalar base / clip, 3.637818 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_593_base_free` | Mac CPU | Scalar base / free, 3.657267 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_593_detached_clip` | Mac CPU | Scalar detached / clip, 3.612399 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_593_detached_free` | Mac CPU | Scalar detached / free, 3.647860 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_593_signed_clip` | Mac CPU | Scalar signed / clip, 3.646965 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_593_signed_free` | Mac CPU | Scalar signed / free, 3.624944 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1151_base_clip` | Mac CPU | Scalar base / clip, 3.660169 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1151_base_free` | Mac CPU | Scalar base / free, 3.677146 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1151_detached_clip` | Mac CPU | Scalar detached / clip, 3.641978 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1151_detached_free` | Mac CPU | Scalar detached / free, 3.712081 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1151_signed_clip` | Mac CPU | Scalar signed / clip, 3.671518 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1151_signed_free` | Mac CPU | Scalar signed / free, 3.668987 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_307_base_clip` | Mac CPU | Scalar base / clip, 3.676694 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_307_base_free` | Mac CPU | Scalar base / free, 3.669592 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_307_detached_clip` | Mac CPU | Scalar detached / clip, 3.652075 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_307_detached_free` | Mac CPU | Scalar detached / free, 3.641991 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_307_signed_clip` | Mac CPU | Scalar signed / clip, 3.664690 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_307_signed_free` | Mac CPU | Scalar signed / free, 3.670001 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_827_base_clip` | Mac CPU | Scalar base / clip, 3.657913 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_827_base_free` | Mac CPU | Scalar base / free, 3.725020 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_827_detached_clip` | Mac CPU | Scalar detached / clip, 3.667891 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_827_detached_free` | Mac CPU | Scalar detached / free, 3.698857 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_827_signed_clip` | Mac CPU | Scalar signed / clip, 3.621176 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_827_signed_free` | Mac CPU | Scalar signed / free, 3.690728 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1543_base_clip` | Mac CPU | Scalar base / clip, 3.630376 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1543_base_free` | Mac CPU | Scalar base / free, 3.632698 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1543_detached_clip` | Mac CPU | Scalar detached / clip, 3.639024 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1543_detached_free` | Mac CPU | Scalar detached / free, 3.643788 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1543_signed_clip` | Mac CPU | Scalar signed / clip, 3.635936 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `clip_1543_signed_free` | Mac CPU | Scalar signed / free, 3.648556 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_B02_1p0` | Mac CPU | screen 200_B02 1.0, 1.263035 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_B02_0p0` | Mac CPU | screen 200_B02 0.0, 1.772494 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_B02_0p5` | Mac CPU | screen 200_B02 0.5, 1.301337 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_B04_1p0` | Mac CPU | screen 200_B04 1.0, 1.261593 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_B04_0p0` | Mac CPU | screen 200_B04 0.0, 1.801285 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_B04_0p5` | Mac CPU | screen 200_B04 0.5, 1.297346 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_D01_1p0` | Mac CPU | screen 200_D01 1.0, 1.282306 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_D01_0p0` | Mac CPU | screen 200_D01 0.0, 1.571199 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_D01_0p5` | Mac CPU | screen 200_D01 0.5, 1.309316 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_D02_1p0` | Mac CPU | screen 200_D02 1.0, 1.273925 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_D02_0p0` | Mac CPU | screen 200_D02 0.0, 1.640044 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_200_D02_0p5` | Mac CPU | screen 200_D02 0.5, 1.308228 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_B02_1p0` | Mac CPU | screen 40_B02 1.0, 1.430559 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_B02_0p0` | Mac CPU | screen 40_B02 0.0, 1.803376 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_B02_0p5` | Mac CPU | screen 40_B02 0.5, 1.455435 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_B04_1p0` | Mac CPU | screen 40_B04 1.0, 1.430890 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_B04_0p0` | Mac CPU | screen 40_B04 0.0, 1.880144 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_B04_0p5` | Mac CPU | screen 40_B04 0.5, 1.463432 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_D01_1p0` | Mac CPU | screen 40_D01 1.0, 1.445785 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_D01_0p0` | Mac CPU | screen 40_D01 0.0, 1.634200 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_D01_0p5` | Mac CPU | screen 40_D01 0.5, 1.467825 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_D02_1p0` | Mac CPU | screen 40_D02 1.0, 1.437071 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_D02_0p0` | Mac CPU | screen 40_D02 0.0, 1.660766 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_screen_40_D02_0p5` | Mac CPU | screen 40_D02 0.5, 1.462255 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B02_1p0` | Mac CPU | confirm 200_B02 1.0, 1.261192 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B02_0p0` | Mac CPU | confirm 200_B02 0.0, 1.721202 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B02_0p5` | Mac CPU | confirm 200_B02 0.5, 1.302062 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B02_direction` | Mac CPU | confirm 200_B02 direction, 1.274747 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B02_norm` | Mac CPU | confirm 200_B02 norm, 1.728740 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B04_1p0` | Mac CPU | confirm 200_B04 1.0, 1.268884 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B04_0p0` | Mac CPU | confirm 200_B04 0.0, 1.752649 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B04_0p5` | Mac CPU | confirm 200_B04 0.5, 1.305345 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B04_direction` | Mac CPU | confirm 200_B04 direction, 1.277436 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_B04_norm` | Mac CPU | confirm 200_B04 norm, 1.758677 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D01_1p0` | Mac CPU | confirm 200_D01 1.0, 1.276792 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D01_0p0` | Mac CPU | confirm 200_D01 0.0, 1.552017 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D01_0p5` | Mac CPU | confirm 200_D01 0.5, 1.308346 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D01_direction` | Mac CPU | confirm 200_D01 direction, 1.281851 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D01_norm` | Mac CPU | confirm 200_D01 norm, 1.553605 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D02_1p0` | Mac CPU | confirm 200_D02 1.0, 1.285762 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D02_0p0` | Mac CPU | confirm 200_D02 0.0, 1.602148 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D02_0p5` | Mac CPU | confirm 200_D02 0.5, 1.317667 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D02_direction` | Mac CPU | confirm 200_D02 direction, 1.289789 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_confirm_200_D02_norm` | Mac CPU | confirm 200_D02 norm, 1.608643 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_B02_1p0` | Mac CPU | distance 200_B02 1.0, 1.263035 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_B02_angular` | Mac CPU | distance 200_B02 angular, 1.267690 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_B02_radial` | Mac CPU | distance 200_B02 radial, 1.266244 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_B04_1p0` | Mac CPU | distance 200_B04 1.0, 1.261593 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_B04_angular` | Mac CPU | distance 200_B04 angular, 1.263410 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_B04_radial` | Mac CPU | distance 200_B04 radial, 1.263289 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_D01_1p0` | Mac CPU | distance 200_D01 1.0, 1.282306 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_D01_angular` | Mac CPU | distance 200_D01 angular, 1.285237 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_D01_radial` | Mac CPU | distance 200_D01 radial, 1.283487 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_D02_1p0` | Mac CPU | distance 200_D02 1.0, 1.273925 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_D02_angular` | Mac CPU | distance 200_D02 angular, 1.276739 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_200_D02_radial` | Mac CPU | distance 200_D02 radial, 1.275432 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_B02_1p0` | Mac CPU | distance 40_B02 1.0, 1.430559 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_B02_angular` | Mac CPU | distance 40_B02 angular, 1.433783 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_B02_radial` | Mac CPU | distance 40_B02 radial, 1.431087 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_B04_1p0` | Mac CPU | distance 40_B04 1.0, 1.430890 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_B04_angular` | Mac CPU | distance 40_B04 angular, 1.432122 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_B04_radial` | Mac CPU | distance 40_B04 radial, 1.431383 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_D01_1p0` | Mac CPU | distance 40_D01 1.0, 1.445785 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_D01_angular` | Mac CPU | distance 40_D01 angular, 1.447697 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_D01_radial` | Mac CPU | distance 40_D01 radial, 1.446272 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_D02_1p0` | Mac CPU | distance 40_D02 1.0, 1.437071 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_D02_angular` | Mac CPU | distance 40_D02 angular, 1.438289 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `route_distance_40_D02_radial` | Mac CPU | distance 40_D02 radial, 1.437391 bpb | [Results](../paper/archive_probes/ROUTE_RESULTS.md) |
| `reuse_2039_base` | Mac CPU | reuse 2039 base, scale 1.0, 3.554092 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2039_detached` | Mac CPU | reuse 2039 detached, scale 1.0, 3.549625 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2039_signed` | Mac CPU | reuse 2039 signed, scale 1.0, 3.547984 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2039_missing` | Mac CPU | reuse 2039 missing, scale 1.0, 3.554650 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2039_blocked_missing` | Mac CPU | reuse 2039 blocked_missing, scale 1.0, 3.546872 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2039_steady` | Mac CPU | reuse 2039 steady, scale 1.0, 3.535975 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2143_base` | Mac CPU | reuse 2143 base, scale 1.0, 3.547964 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2143_detached` | Mac CPU | reuse 2143 detached, scale 1.0, 3.544173 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2143_signed` | Mac CPU | reuse 2143 signed, scale 1.0, 3.547846 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2143_missing` | Mac CPU | reuse 2143 missing, scale 1.0, 3.553230 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2143_blocked_missing` | Mac CPU | reuse 2143 blocked_missing, scale 1.0, 3.543067 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2143_steady` | Mac CPU | reuse 2143 steady, scale 1.0, 3.549249 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2281_base` | Mac CPU | reuse 2281 base, scale 1.0, 3.551131 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2281_detached` | Mac CPU | reuse 2281 detached, scale 1.0, 3.549035 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2281_signed` | Mac CPU | reuse 2281 signed, scale 1.0, 3.545764 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2281_missing` | Mac CPU | reuse 2281 missing, scale 1.0, 3.557927 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2281_blocked_missing` | Mac CPU | reuse 2281 blocked_missing, scale 1.0, 3.545546 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2281_steady` | Mac CPU | reuse 2281 steady, scale 1.0, 3.546033 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2417_base` | Mac CPU | reuse 2417 base, scale 1.0, 3.548952 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2417_detached` | Mac CPU | reuse 2417 detached, scale 1.0, 3.547496 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2417_signed` | Mac CPU | reuse 2417 signed, scale 1.0, 3.532686 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2417_missing` | Mac CPU | reuse 2417 missing, scale 1.0, 3.549172 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2417_blocked_missing` | Mac CPU | reuse 2417 blocked_missing, scale 1.0, 3.554442 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2417_steady` | Mac CPU | reuse 2417 steady, scale 1.0, 3.543907 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2081_base` | Mac CPU | reuse 2081 base, scale 1.0, 3.566067 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2081_detached` | Mac CPU | reuse 2081 detached, scale 1.0, 3.549547 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2081_signed` | Mac CPU | reuse 2081 signed, scale 1.0, 3.547193 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2081_missing` | Mac CPU | reuse 2081 missing, scale 1.0, 3.547447 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2081_blocked_missing` | Mac CPU | reuse 2081 blocked_missing, scale 1.0, 3.553358 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2081_steady` | Mac CPU | reuse 2081 steady, scale 1.0, 3.547367 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2203_base` | Mac CPU | reuse 2203 base, scale 1.0, 3.580648 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2203_detached` | Mac CPU | reuse 2203 detached, scale 1.0, 3.581785 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2203_signed` | Mac CPU | reuse 2203 signed, scale 1.0, 3.576782 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2203_missing` | Mac CPU | reuse 2203 missing, scale 1.0, 3.589913 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2203_blocked_missing` | Mac CPU | reuse 2203 blocked_missing, scale 1.0, 3.587795 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2203_steady` | Mac CPU | reuse 2203 steady, scale 1.0, 3.571777 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2347_base` | Mac CPU | reuse 2347 base, scale 1.0, 3.552262 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2347_detached` | Mac CPU | reuse 2347 detached, scale 1.0, 3.555215 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2347_signed` | Mac CPU | reuse 2347 signed, scale 1.0, 3.542826 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2347_missing` | Mac CPU | reuse 2347 missing, scale 1.0, 3.561400 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2347_blocked_missing` | Mac CPU | reuse 2347 blocked_missing, scale 1.0, 3.559153 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2347_steady` | Mac CPU | reuse 2347 steady, scale 1.0, 3.541743 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2503_base` | Mac CPU | reuse 2503 base, scale 1.0, 3.548541 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2503_detached` | Mac CPU | reuse 2503 detached, scale 1.0, 3.547117 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2503_signed` | Mac CPU | reuse 2503 signed, scale 1.0, 3.554357 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2503_missing` | Mac CPU | reuse 2503 missing, scale 1.0, 3.554623 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2503_blocked_missing` | Mac CPU | reuse 2503 blocked_missing, scale 1.0, 3.550667 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `reuse_2503_steady` | Mac CPU | reuse 2503 steady, scale 1.0, 3.550033 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_calibration_3threads` | Mac CPU | Stopped before scoring after thread-count mismatch of 2.64e-8 bpb in the calibration batch | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B02_early` | Mac CPU | depth B02 early unfiltered 1.297039 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B02_late` | Mac CPU | depth B02 late unfiltered 1.576723 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B02_odd` | Mac CPU | depth B02 odd unfiltered 1.401949 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B02_even` | Mac CPU | depth B02 even unfiltered 1.449787 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B04_early` | Mac CPU | depth B04 early unfiltered 1.304903 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B04_late` | Mac CPU | depth B04 late unfiltered 1.600685 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B04_odd` | Mac CPU | depth B04 odd unfiltered 1.378268 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_B04_even` | Mac CPU | depth B04 even unfiltered 1.474085 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D01_early` | Mac CPU | depth D01 early unfiltered 1.304846 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D01_late` | Mac CPU | depth D01 late unfiltered 1.448349 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D01_odd` | Mac CPU | depth D01 odd unfiltered 1.325986 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D01_even` | Mac CPU | depth D01 even unfiltered 1.408370 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D02_early` | Mac CPU | depth D02 early unfiltered 1.316298 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D02_late` | Mac CPU | depth D02 late unfiltered 1.477590 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D02_odd` | Mac CPU | depth D02 odd unfiltered 1.357621 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `depth_200_D02_even` | Mac CPU | depth D02 even unfiltered 1.407255 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B02_current` | Mac CPU | taps B02 current unfiltered 1.263368 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B02_past` | Mac CPU | taps B02 past unfiltered 1.737962 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B02_short_current` | Mac CPU | taps B02 short_current unfiltered 1.263368 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B02_short_past` | Mac CPU | taps B02 short_past unfiltered 1.263227 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B04_current` | Mac CPU | taps B04 current unfiltered 1.261711 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B04_past` | Mac CPU | taps B04 past unfiltered 1.754268 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B04_short_current` | Mac CPU | taps B04 short_current unfiltered 1.261711 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_B04_short_past` | Mac CPU | taps B04 short_past unfiltered 1.261633 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D01_current` | Mac CPU | taps D01 current unfiltered 1.282233 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D01_past` | Mac CPU | taps D01 past unfiltered 1.555547 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D01_short_current` | Mac CPU | taps D01 short_current unfiltered 1.282233 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D01_short_past` | Mac CPU | taps D01 short_past unfiltered 1.282677 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D02_current` | Mac CPU | taps D02 current unfiltered 1.274744 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D02_past` | Mac CPU | taps D02 past unfiltered 1.616793 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D02_short_current` | Mac CPU | taps D02 short_current unfiltered 1.274744 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `taps_200_D02_short_past` | Mac CPU | taps D02 short_past unfiltered 1.275286 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_40_B01` | Mac CPU | 40_B01 first value lag weight share 0.012471 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_40_B03` | Mac CPU | 40_B03 first value lag weight share 0.016555 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_40_B02` | Mac CPU | 40_B02 first value lag weight share 0.008830 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_40_B04` | Mac CPU | 40_B04 first value lag weight share 0.009608 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_40_D01` | Mac CPU | 40_D01 first value lag weight share 0.017856 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_40_D02` | Mac CPU | 40_D02 first value lag weight share 0.019713 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_200_B01` | Mac CPU | 200_B01 first value lag weight share 0.014331 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_200_B03` | Mac CPU | 200_B03 first value lag weight share 0.016676 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_200_B02` | Mac CPU | 200_B02 first value lag weight share 0.006376 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_200_B04` | Mac CPU | 200_B04 first value lag weight share 0.007870 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_200_D01` | Mac CPU | 200_D01 first value lag weight share 0.021379 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `tap_weights_200_D02` | Mac CPU | 200_D02 first value lag weight share 0.023062 | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `replica_dry_B06` | Mac CPU | Local B06 two-step synthetic wiring check, excluded from results | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `replica_dry_D03` | Mac CPU | Local D03 two-step synthetic wiring check, excluded from results | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2609_base` | Mac CPU | steady 2609 base, scale 1.0, 3.569879 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2609_signed` | Mac CPU | steady 2609 signed, scale 1.0, 3.561812 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2609_steady` | Mac CPU | steady 2609 steady, scale 0.75, 3.559070 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2741_base` | Mac CPU | steady 2741 base, scale 1.0, 3.584281 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2741_signed` | Mac CPU | steady 2741 signed, scale 1.0, 3.572612 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2741_steady` | Mac CPU | steady 2741 steady, scale 0.75, 3.579767 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2887_base` | Mac CPU | steady 2887 base, scale 1.0, 3.562469 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2887_signed` | Mac CPU | steady 2887 signed, scale 1.0, 3.551038 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2887_steady` | Mac CPU | steady 2887 steady, scale 0.75, 3.567633 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_3011_base` | Mac CPU | steady 3011 base, scale 1.0, 3.578451 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_3011_signed` | Mac CPU | steady 3011 signed, scale 1.0, 3.574179 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_3011_steady` | Mac CPU | steady 3011 steady, scale 0.75, 3.581922 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2683_base` | Mac CPU | steady 2683 base, scale 1.0, 3.583726 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2683_signed` | Mac CPU | steady 2683 signed, scale 1.0, 3.563976 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2683_steady` | Mac CPU | steady 2683 steady, scale 0.75, 3.578902 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2819_base` | Mac CPU | steady 2819 base, scale 1.0, 3.588777 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2819_signed` | Mac CPU | steady 2819 signed, scale 1.0, 3.576064 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2819_steady` | Mac CPU | steady 2819 steady, scale 0.75, 3.575093 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2963_base` | Mac CPU | steady 2963 base, scale 1.0, 3.605357 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2963_signed` | Mac CPU | steady 2963 signed, scale 1.0, 3.598287 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_2963_steady` | Mac CPU | steady 2963 steady, scale 0.75, 3.598259 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_3083_base` | Mac CPU | steady 3083 base, scale 1.0, 3.588282 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_3083_signed` | Mac CPU | steady 3083 signed, scale 1.0, 3.555812 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `steady_3083_steady` | Mac CPU | steady 3083 steady, scale 0.75, 3.559509 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2039_current` | Mac CPU | Local source factorial, current seed 2039, 3.545441 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2039_late` | Mac CPU | Local source factorial, late seed 2039, 3.545698 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2039_current_late` | Mac CPU | Local source factorial, current_late seed 2039, 3.547055 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2143_current` | Mac CPU | Local source factorial, current seed 2143, 3.545333 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2143_late` | Mac CPU | Local source factorial, late seed 2143, 3.550034 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2143_current_late` | Mac CPU | Local source factorial, current_late seed 2143, 3.547240 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2281_current` | Mac CPU | Local source factorial, current seed 2281, 3.542054 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2281_late` | Mac CPU | Local source factorial, late seed 2281, 3.544814 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2281_current_late` | Mac CPU | Local source factorial, current_late seed 2281, 3.546347 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2417_current` | Mac CPU | Local source factorial, current seed 2417, 3.530323 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2417_late` | Mac CPU | Local source factorial, late seed 2417, 3.538424 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2417_current_late` | Mac CPU | Local source factorial, current_late seed 2417, 3.532692 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2081_current` | Mac CPU | Local source factorial, current seed 2081, 3.548786 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2081_late` | Mac CPU | Local source factorial, late seed 2081, 3.564948 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2081_current_late` | Mac CPU | Local source factorial, current_late seed 2081, 3.558038 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2203_current` | Mac CPU | Local source factorial, current seed 2203, 3.575215 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2203_late` | Mac CPU | Local source factorial, late seed 2203, 3.572984 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2203_current_late` | Mac CPU | Local source factorial, current_late seed 2203, 3.578597 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2347_current` | Mac CPU | Local source factorial, current seed 2347, 3.549408 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2347_late` | Mac CPU | Local source factorial, late seed 2347, 3.545067 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2347_current_late` | Mac CPU | Local source factorial, current_late seed 2347, 3.547425 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2503_current` | Mac CPU | Local source factorial, current seed 2503, 3.543053 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2503_late` | Mac CPU | Local source factorial, late seed 2503, 3.547481 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `local_2503_current_late` | Mac CPU | Local source factorial, current_late seed 2503, 3.551242 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_2609_current` | Mac CPU | Local source factorial, current seed 2609, 3.555742 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_2741_current` | Mac CPU | Local source factorial, current seed 2741, 3.574748 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_2887_current` | Mac CPU | Local source factorial, current seed 2887, 3.558524 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_3011_current` | Mac CPU | Local source factorial, current seed 3011, 3.578736 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_2683_current` | Mac CPU | Local source factorial, current seed 2683, 3.575584 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_2819_current` | Mac CPU | Local source factorial, current seed 2819, 3.581955 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_2963_current` | Mac CPU | Local source factorial, current seed 2963, 3.595914 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `current_3083_current` | Mac CPU | Local source factorial, current seed 3083, 3.556143 bpb | [Results](../paper/archive_probes/REUSE_RESULTS.md) |
| `codebook0_2039_frozen` | Mac CPU | Token code control, frozen seed 2039, 3.560240 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2039_shared` | Mac CPU | Token code control, shared seed 2039, 3.552198 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2039_blocked` | Mac CPU | Token code control, blocked seed 2039, 3.549577 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2143_frozen` | Mac CPU | Token code control, frozen seed 2143, 3.536333 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2143_shared` | Mac CPU | Token code control, shared seed 2143, 3.546465 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2143_blocked` | Mac CPU | Token code control, blocked seed 2143, 3.546994 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2281_frozen` | Mac CPU | Token code control, frozen seed 2281, 3.551664 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2281_shared` | Mac CPU | Token code control, shared seed 2281, 3.561560 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2281_blocked` | Mac CPU | Token code control, blocked seed 2281, 3.548212 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2417_frozen` | Mac CPU | Token code control, frozen seed 2417, 3.548860 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2417_shared` | Mac CPU | Token code control, shared seed 2417, 3.529449 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2417_blocked` | Mac CPU | Token code control, blocked seed 2417, 3.540971 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2081_frozen` | Mac CPU | Token code control, frozen seed 2081, 3.555349 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2081_shared` | Mac CPU | Token code control, shared seed 2081, 3.557583 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2081_blocked` | Mac CPU | Token code control, blocked seed 2081, 3.553920 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2203_frozen` | Mac CPU | Token code control, frozen seed 2203, 3.574974 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2203_shared` | Mac CPU | Token code control, shared seed 2203, 3.581891 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2203_blocked` | Mac CPU | Token code control, blocked seed 2203, 3.575563 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2347_frozen` | Mac CPU | Token code control, frozen seed 2347, 3.555381 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2347_shared` | Mac CPU | Token code control, shared seed 2347, 3.560957 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2347_blocked` | Mac CPU | Token code control, blocked seed 2347, 3.538442 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2503_frozen` | Mac CPU | Token code control, frozen seed 2503, 3.551148 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2503_shared` | Mac CPU | Token code control, shared seed 2503, 3.544125 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook0_2503_blocked` | Mac CPU | Token code control, blocked seed 2503, 3.543168 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_2609_blocked` | Mac CPU | Token code control, blocked seed 2609, 3.560206 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_2741_blocked` | Mac CPU | Token code control, blocked seed 2741, 3.576316 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_2887_blocked` | Mac CPU | Token code control, blocked seed 2887, 3.573294 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_3011_blocked` | Mac CPU | Token code control, blocked seed 3011, 3.581455 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_2683_blocked` | Mac CPU | Token code control, blocked seed 2683, 3.555165 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_2819_blocked` | Mac CPU | Token code control, blocked seed 2819, 3.589850 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_2963_blocked` | Mac CPU | Token code control, blocked seed 2963, 3.610581 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `codebook1_3083_blocked` | Mac CPU | Token code control, blocked seed 3083, 3.568873 bpb | [Results](../paper/archive_probes/CODEBOOK_RESULTS.md) |
| `choice_confirm_200_B02_intact` | Mac CPU | Choice replay 200M B02, intact, 48.252% top-one, 1.28231 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_B02_half` | Mac CPU | Choice replay 200M B02, half, 47.483% top-one, 1.32335 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_B02_removed` | Mac CPU | Choice replay 200M B02, removed, 39.176% top-one, 1.74063 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_B04_intact` | Mac CPU | Choice replay 200M B04, intact, 48.175% top-one, 1.29101 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_B04_half` | Mac CPU | Choice replay 200M B04, half, 47.265% top-one, 1.32770 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_B04_removed` | Mac CPU | Choice replay 200M B04, removed, 38.707% top-one, 1.77492 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_D01_intact` | Mac CPU | Choice replay 200M D01, intact, 47.892% top-one, 1.29876 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_D01_half` | Mac CPU | Choice replay 200M D01, half, 47.271% top-one, 1.33081 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_D01_removed` | Mac CPU | Choice replay 200M D01, removed, 42.191% top-one, 1.57602 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_D02_intact` | Mac CPU | Choice replay 200M D02, intact, 47.756% top-one, 1.30919 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_D02_half` | Mac CPU | Choice replay 200M D02, half, 47.085% top-one, 1.34105 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_confirm_200_D02_removed` | Mac CPU | Choice replay 200M D02, removed, 41.851% top-one, 1.62720 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_B02_intact` | Mac CPU | Choice replay 40M B02, intact, 45.389% top-one, 1.45372 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_B02_half` | Mac CPU | Choice replay 40M B02, half, 44.839% top-one, 1.47883 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_B02_removed` | Mac CPU | Choice replay 40M B02, removed, 39.297% top-one, 1.83666 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_B04_intact` | Mac CPU | Choice replay 40M B04, intact, 45.051% top-one, 1.45311 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_B04_half` | Mac CPU | Choice replay 40M B04, half, 44.593% top-one, 1.48601 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_B04_removed` | Mac CPU | Choice replay 40M B04, removed, 38.067% top-one, 1.91555 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_D01_intact` | Mac CPU | Choice replay 40M D01, intact, 44.947% top-one, 1.46886 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_D01_half` | Mac CPU | Choice replay 40M D01, half, 44.495% top-one, 1.49101 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_D01_removed` | Mac CPU | Choice replay 40M D01, removed, 41.813% top-one, 1.65986 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_D02_intact` | Mac CPU | Choice replay 40M D02, intact, 45.087% top-one, 1.45968 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_D02_half` | Mac CPU | Choice replay 40M D02, half, 44.710% top-one, 1.48536 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_40_D02_removed` | Mac CPU | Choice replay 40M D02, removed, 41.460% top-one, 1.68462 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_B02_intact` | Mac CPU | Choice replay 200M B02, intact, 48.746% top-one, 1.28309 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_B02_half` | Mac CPU | Choice replay 200M B02, half, 47.895% top-one, 1.32204 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_B02_removed` | Mac CPU | Choice replay 200M B02, removed, 39.464% top-one, 1.80937 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_B04_intact` | Mac CPU | Choice replay 200M B04, intact, 48.823% top-one, 1.28354 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_B04_half` | Mac CPU | Choice replay 200M B04, half, 47.806% top-one, 1.31946 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_B04_removed` | Mac CPU | Choice replay 200M B04, removed, 39.721% top-one, 1.84213 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_D01_intact` | Mac CPU | Choice replay 200M D01, intact, 48.149% top-one, 1.30448 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_D01_half` | Mac CPU | Choice replay 200M D01, half, 47.720% top-one, 1.33220 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_D01_removed` | Mac CPU | Choice replay 200M D01, removed, 43.141% top-one, 1.60299 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_D02_intact` | Mac CPU | Choice replay 200M D02, intact, 48.386% top-one, 1.29539 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_D02_half` | Mac CPU | Choice replay 200M D02, half, 47.857% top-one, 1.33036 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `choice_screen_200_D02_removed` | Mac CPU | Choice replay 200M D02, removed, 42.647% top-one, 1.67152 bpb | [Results](../paper/archive_probes/CHOICE_RESULTS.md) |
| `steer_3163_full` | Mac CPU | Steering recipient dependence, full seed 3163, 3.564348 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3163_neither` | Mac CPU | Steering recipient dependence, neither seed 3163, 3.561172 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3163_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3163, 3.564114 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3163_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3163, 3.561580 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3163_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3163, 3.568869 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3163_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3163, 3.560349 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3229_full` | Mac CPU | Steering recipient dependence, full seed 3229, 3.581630 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3229_neither` | Mac CPU | Steering recipient dependence, neither seed 3229, 3.586459 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3229_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3229, 3.582240 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3229_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3229, 3.586972 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3229_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3229, 3.585114 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3229_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3229, 3.579829 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3301_full` | Mac CPU | Steering recipient dependence, full seed 3301, 3.560853 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3301_neither` | Mac CPU | Steering recipient dependence, neither seed 3301, 3.562674 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3301_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3301, 3.572414 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3301_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3301, 3.564692 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3301_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3301, 3.562614 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3301_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3301, 3.568260 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3373_full` | Mac CPU | Steering recipient dependence, full seed 3373, 3.566497 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3373_neither` | Mac CPU | Steering recipient dependence, neither seed 3373, 3.561361 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3373_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3373, 3.569505 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3373_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3373, 3.572273 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3373_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3373, 3.581481 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3373_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3373, 3.562444 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3449_full` | Mac CPU | Steering recipient dependence, full seed 3449, 3.568076 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3449_neither` | Mac CPU | Steering recipient dependence, neither seed 3449, 3.578869 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3449_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3449, 3.576260 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3449_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3449, 3.574563 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3449_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3449, 3.578350 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3449_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3449, 3.566768 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3517_full` | Mac CPU | Steering recipient dependence, full seed 3517, 3.598847 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3517_neither` | Mac CPU | Steering recipient dependence, neither seed 3517, 3.602692 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3517_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3517, 3.606676 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3517_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3517, 3.598261 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3517_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3517, 3.604507 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3517_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3517, 3.614620 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3581_full` | Mac CPU | Steering recipient dependence, full seed 3581, 3.549633 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3581_neither` | Mac CPU | Steering recipient dependence, neither seed 3581, 3.560682 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3581_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3581, 3.565414 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3581_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3581, 3.561753 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3581_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3581, 3.560453 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3581_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3581, 3.564712 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3659_full` | Mac CPU | Steering recipient dependence, full seed 3659, 3.548906 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3659_neither` | Mac CPU | Steering recipient dependence, neither seed 3659, 3.571946 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3659_return_early` | Mac CPU | Steering recipient dependence, return_early seed 3659, 3.558928 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3659_return_late` | Mac CPU | Steering recipient dependence, return_late seed 3659, 3.565330 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3659_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3659, 3.556527 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_3659_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3659, 3.572190 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3733_full` | Mac CPU | Steering recipient dependence, full seed 3733, 3.580364 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3733_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3733, 3.566438 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3733_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3733, 3.561022 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3803_full` | Mac CPU | Steering recipient dependence, full seed 3803, 3.564918 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3803_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3803, 3.566559 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3803_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3803, 3.591051 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3877_full` | Mac CPU | Steering recipient dependence, full seed 3877, 3.556896 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3877_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3877, 3.567807 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3877_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3877, 3.571809 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3947_full` | Mac CPU | Steering recipient dependence, full seed 3947, 3.579140 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3947_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 3947, 3.588875 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_3947_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 3947, 3.577133 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4019_full` | Mac CPU | Steering recipient dependence, full seed 4019, 3.566353 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4019_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 4019, 3.556704 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4019_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 4019, 3.554915 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4091_full` | Mac CPU | Steering recipient dependence, full seed 4091, 3.560287 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4091_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 4091, 3.533361 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4091_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 4091, 3.545386 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4159_full` | Mac CPU | Steering recipient dependence, full seed 4159, 3.560609 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4159_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 4159, 3.556248 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4159_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 4159, 3.557006 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4231_full` | Mac CPU | Steering recipient dependence, full seed 4231, 3.559856 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4231_favor_early` | Mac CPU | Steering recipient dependence, favor_early seed 4231, 3.559531 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `steer_repeat_4231_favor_late` | Mac CPU | Steering recipient dependence, favor_late seed 4231, 3.581700 bpb | [Results](../paper/archive_probes/STEER_RESULTS.md) |
| `repair_3163_teacher` | Mac CPU | Teacher replay, teacher seed 3163, intact condition 3.564348 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3163_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3163, late condition 3.570440 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3163_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3163, late condition 3.570082 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3163_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3163, late condition 3.566904 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3163_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3163, early condition 3.566569 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3163_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3163, early condition 3.565671 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3163_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3163, early condition 3.560947 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3229_teacher` | Mac CPU | Teacher replay, teacher seed 3229, intact condition 3.581630 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3229_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3229, late condition 3.590864 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3229_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3229, late condition 3.588964 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3229_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3229, late condition 3.579324 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3229_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3229, early condition 3.586916 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3229_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3229, early condition 3.585272 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3229_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3229, early condition 3.574752 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3301_teacher` | Mac CPU | Teacher replay, teacher seed 3301, intact condition 3.560853 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3301_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3301, late condition 3.566562 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3301_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3301, late condition 3.565906 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3301_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3301, late condition 3.558770 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3301_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3301, early condition 3.567738 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3301_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3301, early condition 3.566636 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3301_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3301, early condition 3.561379 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3373_teacher` | Mac CPU | Teacher replay, teacher seed 3373, intact condition 3.566497 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3373_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3373, late condition 3.578111 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3373_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3373, late condition 3.576217 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3373_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3373, late condition 3.565960 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3373_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3373, early condition 3.586402 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3373_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3373, early condition 3.578951 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3373_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3373, early condition 3.573874 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3449_teacher` | Mac CPU | Teacher replay, teacher seed 3449, intact condition 3.568076 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3449_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3449, late condition 3.573604 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3449_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3449, late condition 3.571302 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3449_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3449, late condition 3.564972 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3449_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3449, early condition 3.570945 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3449_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3449, early condition 3.571694 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3449_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3449, early condition 3.563848 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3517_teacher` | Mac CPU | Teacher replay, teacher seed 3517, intact condition 3.598847 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3517_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3517, late condition 3.602634 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3517_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3517, late condition 3.602421 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3517_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3517, late condition 3.593378 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3517_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3517, early condition 3.605687 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3517_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3517, early condition 3.603705 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3517_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3517, early condition 3.597840 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3581_teacher` | Mac CPU | Teacher replay, teacher seed 3581, intact condition 3.549633 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3581_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3581, late condition 3.553081 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3581_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3581, late condition 3.552321 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3581_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3581, late condition 3.543841 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3581_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3581, early condition 3.558510 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3581_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3581, early condition 3.557510 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3581_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3581, early condition 3.553956 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3659_teacher` | Mac CPU | Teacher replay, teacher seed 3659, intact condition 3.548906 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3659_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 3659, late condition 3.552434 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3659_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 3659, late condition 3.552159 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3659_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 3659, late condition 3.546152 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3659_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 3659, early condition 3.552434 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3659_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 3659, early condition 3.552222 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_3659_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 3659, early condition 3.548568 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4327_teacher` | Mac CPU | New teacher, teacher seed 4327, intact condition 3.554755 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4327_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4327, late condition 3.555115 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4327_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4327, late condition 3.555958 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4327_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4327, late condition 3.546262 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4327_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4327, early condition 3.594881 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4327_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4327, early condition 3.588589 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4327_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4327, early condition 3.587818 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4391_teacher` | Mac CPU | New teacher, teacher seed 4391, intact condition 3.555340 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4391_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4391, late condition 3.567105 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4391_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4391, late condition 3.564791 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4391_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4391, late condition 3.558334 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4391_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4391, early condition 3.575760 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4391_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4391, early condition 3.570837 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4391_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4391, early condition 3.565908 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4481_teacher` | Mac CPU | New teacher, teacher seed 4481, intact condition 3.564036 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4481_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4481, late condition 3.568189 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4481_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4481, late condition 3.569269 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4481_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4481, late condition 3.558395 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4481_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4481, early condition 3.568136 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4481_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4481, early condition 3.567662 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4481_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4481, early condition 3.557350 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4549_teacher` | Mac CPU | New teacher, teacher seed 4549, intact condition 3.582301 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4549_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4549, late condition 3.586765 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4549_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4549, late condition 3.584423 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4549_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4549, late condition 3.578463 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4549_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4549, early condition 3.587542 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4549_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4549, early condition 3.585623 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4549_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4549, early condition 3.582476 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4621_teacher` | Mac CPU | New teacher, teacher seed 4621, intact condition 3.574506 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4621_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4621, late condition 3.585247 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4621_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4621, late condition 3.581743 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4621_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4621, late condition 3.568938 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4621_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4621, early condition 3.581743 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4621_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4621, early condition 3.580995 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4621_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4621, early condition 3.569882 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4703_teacher` | Mac CPU | New teacher, teacher seed 4703, intact condition 3.559025 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4703_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4703, late condition 3.576451 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4703_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4703, late condition 3.569738 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4703_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4703, late condition 3.562025 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4703_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4703, early condition 3.565313 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4703_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4703, early condition 3.564792 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4703_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4703, early condition 3.555816 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4783_teacher` | Mac CPU | New teacher, teacher seed 4783, intact condition 3.559362 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4783_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4783, late condition 3.567056 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4783_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4783, late condition 3.564991 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4783_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4783, late condition 3.552396 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4783_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4783, early condition 3.577047 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4783_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4783, early condition 3.573288 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4783_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4783, early condition 3.568673 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4861_teacher` | Mac CPU | New teacher, teacher seed 4861, intact condition 3.574507 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4861_early_gate` | Mac CPU | Frozen teacher repair, early_gate seed 4861, late condition 3.582203 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4861_early_matrix` | Mac CPU | Frozen teacher repair, early_matrix seed 4861, late condition 3.579649 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4861_early_labels` | Mac CPU | Frozen teacher repair, early_labels seed 4861, late condition 3.574200 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4861_late_gate` | Mac CPU | Frozen teacher repair, late_gate seed 4861, early condition 3.578259 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4861_late_matrix` | Mac CPU | Frozen teacher repair, late_matrix seed 4861, early condition 3.577682 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_4861_late_labels` | Mac CPU | Frozen teacher repair, late_labels seed 4861, early condition 3.573419 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3163_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3163 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3163_early` | Mac CPU | Intact training with labels, early adapted seed 3163, intact 3.560255 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3163_late` | Mac CPU | Intact training with labels, late adapted seed 3163, intact 3.558549 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3229_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3229 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3229_early` | Mac CPU | Intact training with labels, early adapted seed 3229, intact 3.569926 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3229_late` | Mac CPU | Intact training with labels, late adapted seed 3229, intact 3.569937 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3301_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3301 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3301_early` | Mac CPU | Intact training with labels, early adapted seed 3301, intact 3.553257 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3301_late` | Mac CPU | Intact training with labels, late adapted seed 3301, intact 3.555187 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3373_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3373 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3373_early` | Mac CPU | Intact training with labels, early adapted seed 3373, intact 3.554627 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3373_late` | Mac CPU | Intact training with labels, late adapted seed 3373, intact 3.557135 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3449_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3449 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3449_early` | Mac CPU | Intact training with labels, early adapted seed 3449, intact 3.559978 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3449_late` | Mac CPU | Intact training with labels, late adapted seed 3449, intact 3.560695 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3517_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3517 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3517_early` | Mac CPU | Intact training with labels, early adapted seed 3517, intact 3.589503 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3517_late` | Mac CPU | Intact training with labels, late adapted seed 3517, intact 3.591506 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3581_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3581 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3581_early` | Mac CPU | Intact training with labels, early adapted seed 3581, intact 3.540388 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3581_late` | Mac CPU | Intact training with labels, late adapted seed 3581, intact 3.544226 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3659_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 3659 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3659_early` | Mac CPU | Intact training with labels, early adapted seed 3659, intact 3.542757 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_intact_3659_late` | Mac CPU | Intact training with labels, late adapted seed 3659, intact 3.544306 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4327_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4327 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4327_early` | Mac CPU | Intact training with labels, early adapted seed 4327, intact 3.545214 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4327_late` | Mac CPU | Intact training with labels, late adapted seed 4327, intact 3.550566 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4391_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4391 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4391_early` | Mac CPU | Intact training with labels, early adapted seed 4391, intact 3.546334 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4391_late` | Mac CPU | Intact training with labels, late adapted seed 4391, intact 3.547634 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4481_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4481 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4481_early` | Mac CPU | Intact training with labels, early adapted seed 4481, intact 3.553012 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4481_late` | Mac CPU | Intact training with labels, late adapted seed 4481, intact 3.554270 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4549_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4549 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4549_early` | Mac CPU | Intact training with labels, early adapted seed 4549, intact 3.574965 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4549_late` | Mac CPU | Intact training with labels, late adapted seed 4549, intact 3.578347 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4621_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4621 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4621_early` | Mac CPU | Intact training with labels, early adapted seed 4621, intact 3.558811 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4621_late` | Mac CPU | Intact training with labels, late adapted seed 4621, intact 3.563968 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4703_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4703 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4703_early` | Mac CPU | Intact training with labels, early adapted seed 4703, intact 3.547911 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4703_late` | Mac CPU | Intact training with labels, late adapted seed 4703, intact 3.549814 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4783_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4783 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4783_early` | Mac CPU | Intact training with labels, early adapted seed 4783, intact 3.545080 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4783_late` | Mac CPU | Intact training with labels, late adapted seed 4783, intact 3.552393 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4861_teacher` | Mac CPU | Matched intact-training control, exact teacher replay 4861 | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4861_early` | Mac CPU | Intact training with labels, early adapted seed 4861, intact 3.566499 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_new_intact_4861_late` | Mac CPU | Intact training with labels, late adapted seed 4861, intact 3.569788 bpb | [Results](../paper/archive_probes/REPAIR_RESULTS.md) |
| `repair_age_4327_teacher` | Mac CPU | Step 960, teacher seed 4327, intact condition 3.064000 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4327_early_matrix` | Mac CPU | Step 960, early matrix seed 4327, late condition 3.076710 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4327_early_labels` | Mac CPU | Step 960, early labels seed 4327, late condition 3.060261 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4327_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4327, late condition 3.061788 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4327_late_matrix` | Mac CPU | Step 960, late matrix seed 4327, early condition 3.084324 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4327_late_labels` | Mac CPU | Step 960, late labels seed 4327, early condition 3.077751 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4327_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4327, early condition 3.080314 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4391_teacher` | Mac CPU | Step 960, teacher seed 4391, intact condition 3.080345 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4391_early_matrix` | Mac CPU | Step 960, early matrix seed 4391, late condition 3.105072 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4391_early_labels` | Mac CPU | Step 960, early labels seed 4391, late condition 3.099804 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4391_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4391, late condition 3.101608 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4391_late_matrix` | Mac CPU | Step 960, late matrix seed 4391, early condition 3.107865 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4391_late_labels` | Mac CPU | Step 960, late labels seed 4391, early condition 3.103695 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4391_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4391, early condition 3.110237 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4481_teacher` | Mac CPU | Step 960, teacher seed 4481, intact condition 3.045182 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4481_early_matrix` | Mac CPU | Step 960, early matrix seed 4481, late condition 3.069524 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4481_early_labels` | Mac CPU | Step 960, early labels seed 4481, late condition 3.063580 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4481_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4481, late condition 3.065715 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4481_late_matrix` | Mac CPU | Step 960, late matrix seed 4481, early condition 3.073611 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4481_late_labels` | Mac CPU | Step 960, late labels seed 4481, early condition 3.069359 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4481_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4481, early condition 3.072134 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4549_teacher` | Mac CPU | Step 960, teacher seed 4549, intact condition 3.080489 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4549_early_matrix` | Mac CPU | Step 960, early matrix seed 4549, late condition 3.092004 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4549_early_labels` | Mac CPU | Step 960, early labels seed 4549, late condition 3.082823 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4549_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4549, late condition 3.084497 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4549_late_matrix` | Mac CPU | Step 960, late matrix seed 4549, early condition 3.105944 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4549_late_labels` | Mac CPU | Step 960, late labels seed 4549, early condition 3.102740 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4549_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4549, early condition 3.104502 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4621_teacher` | Mac CPU | Step 960, teacher seed 4621, intact condition 3.046350 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4621_early_matrix` | Mac CPU | Step 960, early matrix seed 4621, late condition 3.072313 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4621_early_labels` | Mac CPU | Step 960, early labels seed 4621, late condition 3.070244 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4621_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4621, late condition 3.074356 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4621_late_matrix` | Mac CPU | Step 960, late matrix seed 4621, early condition 3.078678 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4621_late_labels` | Mac CPU | Step 960, late labels seed 4621, early condition 3.075381 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4621_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4621, early condition 3.077033 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4703_teacher` | Mac CPU | Step 960, teacher seed 4703, intact condition 3.080600 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4703_early_matrix` | Mac CPU | Step 960, early matrix seed 4703, late condition 3.100390 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4703_early_labels` | Mac CPU | Step 960, early labels seed 4703, late condition 3.089402 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4703_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4703, late condition 3.093201 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4703_late_matrix` | Mac CPU | Step 960, late matrix seed 4703, early condition 3.100977 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4703_late_labels` | Mac CPU | Step 960, late labels seed 4703, early condition 3.091824 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4703_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4703, early condition 3.094053 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4783_teacher` | Mac CPU | Step 960, teacher seed 4783, intact condition 3.059957 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4783_early_matrix` | Mac CPU | Step 960, early matrix seed 4783, late condition 3.082802 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4783_early_labels` | Mac CPU | Step 960, early labels seed 4783, late condition 3.072287 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4783_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4783, late condition 3.075000 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4783_late_matrix` | Mac CPU | Step 960, late matrix seed 4783, early condition 3.106333 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4783_late_labels` | Mac CPU | Step 960, late labels seed 4783, early condition 3.106506 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4783_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4783, early condition 3.115523 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4861_teacher` | Mac CPU | Step 960, teacher seed 4861, intact condition 3.073040 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4861_early_matrix` | Mac CPU | Step 960, early matrix seed 4861, late condition 3.085383 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4861_early_labels` | Mac CPU | Step 960, early labels seed 4861, late condition 3.074909 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4861_early_ordinary` | Mac CPU | Step 960, early ordinary seed 4861, late condition 3.076459 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4861_late_matrix` | Mac CPU | Step 960, late matrix seed 4861, early condition 3.092389 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4861_late_labels` | Mac CPU | Step 960, late labels seed 4861, early condition 3.085365 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `repair_age_4861_late_ordinary` | Mac CPU | Step 960, late ordinary seed 4861, early condition 3.086319 bpb | [Results](../paper/archive_probes/REPAIR_AGE_RESULTS.md) |
| `replay_4327_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4327, late removed 3.545530 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4327, late removed 3.545644 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4327, early removed 3.588955 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4327, early removed 3.595155 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4327, late removed 3.061650 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4327, late removed 3.063627 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4327, early removed 3.078354 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4327, early removed 3.080909 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4327, late removed 3.061173 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4327, late removed 3.062525 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4327, early removed 3.079087 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4327_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4327, early removed 3.081745 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4391, late removed 3.558316 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4391, late removed 3.559239 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4391, early removed 3.566710 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4391, early removed 3.574607 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4391, late removed 3.100727 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4391, late removed 3.102162 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4391, early removed 3.103117 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4391, early removed 3.109294 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4391, late removed 3.100421 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4391, late removed 3.102237 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4391, early removed 3.105479 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4391_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4391, early removed 3.112917 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4481, late removed 3.557985 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4481, late removed 3.557907 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4481, early removed 3.556822 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4481, early removed 3.557265 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4481, late removed 3.062554 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4481, late removed 3.064039 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4481, early removed 3.069397 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4481, early removed 3.071887 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4481, late removed 3.065060 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4481, late removed 3.067153 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4481, early removed 3.071599 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4481_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4481, early removed 3.074656 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4549, late removed 3.579047 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4549, late removed 3.579365 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4549, early removed 3.582376 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4549, early removed 3.582930 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4549, late removed 3.081940 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4549, late removed 3.083118 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4549, early removed 3.103001 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4549, early removed 3.104657 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4549, late removed 3.083096 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4549, late removed 3.083852 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4549, early removed 3.103823 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4549_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4549, early removed 3.105864 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4621, late removed 3.568654 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4621, late removed 3.569189 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4621, early removed 3.569665 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4621, early removed 3.570324 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4621, late removed 3.069282 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4621, late removed 3.073464 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4621, early removed 3.075567 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4621, early removed 3.077480 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4621, late removed 3.070112 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4621, late removed 3.074051 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4621, early removed 3.077589 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4621_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4621, early removed 3.079498 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4703, late removed 3.561281 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4703, late removed 3.569301 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4703, early removed 3.556252 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4703, early removed 3.556672 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4703, late removed 3.089179 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4703, late removed 3.094615 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4703, early removed 3.090800 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4703, early removed 3.093146 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4703, late removed 3.091531 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4703, late removed 3.098337 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4703, early removed 3.093322 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4703_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4703, early removed 3.096053 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4783, late removed 3.552801 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4783, late removed 3.553282 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4783, early removed 3.568283 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4783, early removed 3.573108 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4783, late removed 3.072332 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4783, late removed 3.075476 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4783, early removed 3.105691 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4783, early removed 3.114156 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4783, late removed 3.074888 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4783, late removed 3.078725 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4783, early removed 3.105762 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4783_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4783, early removed 3.114442 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_240_240_early_labels` | Mac CPU | Replay 177–240 at step 240, early labels seed 4861, late removed 3.573859 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_240_240_early_ordinary` | Mac CPU | Replay 177–240 at step 240, early ordinary seed 4861, late removed 3.574643 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_240_240_late_labels` | Mac CPU | Replay 177–240 at step 240, late labels seed 4861, early removed 3.573211 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_240_240_late_ordinary` | Mac CPU | Replay 177–240 at step 240, late ordinary seed 4861, early removed 3.573487 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_240_early_labels` | Mac CPU | Replay 177–240 at step 960, early labels seed 4861, late removed 3.075693 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_240_early_ordinary` | Mac CPU | Replay 177–240 at step 960, early ordinary seed 4861, late removed 3.076816 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_240_late_labels` | Mac CPU | Replay 177–240 at step 960, late labels seed 4861, early removed 3.086199 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_240_late_ordinary` | Mac CPU | Replay 177–240 at step 960, late ordinary seed 4861, early removed 3.087015 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_960_early_labels` | Mac CPU | Replay 897–960 at step 960, early labels seed 4861, late removed 3.076715 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_960_early_ordinary` | Mac CPU | Replay 897–960 at step 960, early ordinary seed 4861, late removed 3.077808 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_960_late_labels` | Mac CPU | Replay 897–960 at step 960, late labels seed 4861, early removed 3.086768 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_4861_960_960_late_ordinary` | Mac CPU | Replay 897–960 at step 960, late ordinary seed 4861, early removed 3.088026 bpb | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4327_240` | Mac CPU | Frozen text control at step 240, model 4327, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4327_960` | Mac CPU | Frozen text control at step 960, model 4327, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4391_240` | Mac CPU | Frozen text control at step 240, model 4391, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4391_960` | Mac CPU | Frozen text control at step 960, model 4391, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4481_240` | Mac CPU | Frozen text control at step 240, model 4481, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4481_960` | Mac CPU | Frozen text control at step 960, model 4481, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4549_240` | Mac CPU | Frozen text control at step 240, model 4549, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4549_960` | Mac CPU | Frozen text control at step 960, model 4549, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4621_240` | Mac CPU | Frozen text control at step 240, model 4621, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4621_960` | Mac CPU | Frozen text control at step 960, model 4621, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4703_240` | Mac CPU | Frozen text control at step 240, model 4703, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4703_960` | Mac CPU | Frozen text control at step 960, model 4703, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4783_240` | Mac CPU | Frozen text control at step 240, model 4783, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4783_960` | Mac CPU | Frozen text control at step 960, model 4783, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4861_240` | Mac CPU | Frozen text control at step 240, model 4861, 2 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `replay_content_4861_960` | Mac CPU | Frozen text control at step 960, model 4861, 3 blocks across 8 streams | [Results](../paper/archive_probes/REPLAY_RESULTS.md) |
| `audit_6533737_aggregate` | Mac CPU | Recomputed stage and zero-shot comparisons, rebuilt archived summaries and checked the public release | [Results](../output/audit-6533737/aggregate.json) |
| `audit_6533737_kernels` | Mac CPU | Compared random KDA and GDN outputs, gradients, step and decode paths with direct references | [Results](../output/audit-6533737/kernels.txt) |
| `audit_6533737_numerics` | Mac CPU and MPS | Reproduced degenerate FP16 outputs and repeated-token GDN fallback instability | [Results](../output/audit-6533737/numerics.txt) |
| `audit_6533737_overlap` | Mac CPU | Exhaustive archive scan found two prefix matches in 39 single documents and none in their scored targets | [Results](../output/audit-6533737/report.json) |
| `audit_6533737_replay` | Mac CPU | Replayed all three matched 200M batch streams and verified each digest | [Results](../output/audit-6533737/sampled.json) |
| `audit_6533737_filtered` | Mac CPU | Eight arms on five masks with paired block intervals. Signed gain survives full-window exclusion | [Results](../output/audit-6533737/filtered.json) |
| `audit_6533737_heads` | Mac CPU | Nine frozen checkpoints on 30 windows. Signed correlation changes from -0.155 to -0.052 after centering heads | [Results](../output/audit-6533737/heads.json) |
| `revision_exact_overlap` | Mac CPU | Exhaustive archive scan reproduced byte-for-byte. Target matches affect 87 Python and two English holdout windows. | [Results](../paper/overlap_audit_exact.json) |
| `revision_validation_pool` | Mac CPU | Two offline validation-only pool builds agreed on 18 Python and seven English sequences. No inference. | [Results](../output/revision-b028f95/validation_only.json) |
| `revision_kernel_gradients` | Mac CPU | Direct recurrence comparisons at chunk widths 7, 16 and 64 after replacing the GDN triangular inverse. | [Results](../output/revision-b028f95/kernels.txt) |
| `revision_gdn_cpu` | Mac CPU | Trained 68M GDN on three repeated-token sequences. Zero greedy disagreements at both chunk widths. | [Results](../output/revision-b028f95/cpu.txt) |
| `revision_mps_memory` | Apple M1 MPS | Stopped the unsynchronized trained FP16 replay under memory pressure. No result used. | [Results](../output/revision-b028f95/README.md) |
| `revision_mps_sync` | Apple M1 MPS | Trained 164M FP16 replay with synchronization. All 252 eager and fused decode steps produced finite nonzero logits. | [Results](../output/revision-b028f95/mps.txt) |
| `revision_direct_gradient` | Mac CPU | Compared direct and detached activation gradients with the chain rule and both norm and direction switches. | [Results](../tests/test_anchor_numerics.py) |
| `level1_decode_bench_v2` | Colab NVIDIA L4 | Unconfounded bf16 decode benchmark (432 trials, 0.80% med CV): 56.2% (164M) and 63.2% (68M) steady-decode peak VRAM cut at B=16 16K with 4.69x-4.93x speedup and 95.4%-95.8% timed bf16 argmax parity. | [Results](../paper/decode_bench_cuda_v2.json) |
| `level1_clean_validation_16k` | Colab NVIDIA L4 | Strictly 0%-overlap validation-only 16K single-doc + fixed >1K foreign-prefix control across 10 checkpoints: 40/40 real>foreign; 3-way decomposition shows Anchor/signed gain is 1K + >1K drift resistance, not extra >1K extraction. | [Results](../paper/clean_validation_16k.json) |
| `level1_swla_niah_200m_signed` | Colab NVIDIA L4 | Direct 3-seed matched 200M signed-only SWLA+Log-N NIAH (B01-B06, 270 cases/len): near-floor <=4.8% exact match; training-free SWLA hurts signed NLL (+0.49 to +0.93 nats over fixed_logn, 3/3 seeds at 4K/16K). | [Results](../paper/swla_niah_200m_signed.json) |
| `ak2_stage1_A0_kimi_base_s42` | Colab NVIDIA L4 | AnchorKDA-2 Stage 1 matched-init baseline (68M, 200M tok, s42, HAS_FLA_KDA=true): 23.2K tok/s steady, 11.40 GiB, hold200 FW-clean 1.05197 (reproduces RTX 4090 B01 1.05046), val-only 16K fixed_logn 0.71058/1.45602, NIAH 16K pp_swla 0/90 (10.48 NLL). | [Results](../output/ak2_stage1/A0_kimi_base_s42_result.json) |
| `ak2_stage1_A5_anchorkda2_ssr_s42` | Colab NVIDIA L4 | AnchorKDA-2 full arm (BlockAttnRes+DualAnchor+SSR=0.5, eager pre-Triton): 18.1K tok/s (+28.5%), 13.02 GiB, hold200 FW-clean 1.02983 (-0.02214, -2.10%, -20.1% tokens to A0 loss), 16K fixed_logn 0.68638/1.42267, NIAH 16K pp_swla 3/90 (5.94 NLL, PP-Fix -0.155 p=0.0035), MultiFile 4K dDCF +0.397 (p=0.0028). | [Results](../output/ak2_stage1/A5_anchorkda2_ssr_s42_result.json) |
| `ak2_stage1_A6_fast_dual_ssr_s42` | Colab NVIDIA L4 | AnchorKDA-2 fast dual-anchor+SSR=0.5 (no BlockAttnRes): 22.3K tok/s (+4.1%), 11.61 GiB, crosses A0 final loss at step 5094 (-16.5% tok, -13.1% steady / -14.6% raw wall-clock saved), hold200 FW-clean 1.03687 (-0.01510), 16K Python fixed_logn 0.71282 (Fgn-1K regression +0.0135), NIAH 16K pp_swla 0/90 (10.10 NLL, PP-Fix +0.123). | [Results](../output/ak2_stage1/A6_fast_dual_ssr_s42_result.json) |
| `ak2_stage1_A5b_base_ssr_s42` | Colab NVIDIA L4 | AnchorKDA-2 SSR=0.5 control on stock Kimi-KDA (0 extra params): 22.9K tok/s (+1.5%), 11.48 GiB, hold200 FW-clean 1.05428 (+0.00231 tax), 16K Python fixed_logn 0.73519 (+0.02461 via Fgn-1K +0.0285), NIAH 16K pp_swla 0/90 (9.45 NLL, cleanest PP-Fix -0.429 82/90 p=4.9e-15), native Code dRF -0.0218 LOO-robust. | [Results](../output/ak2_stage1/A5b_base_ssr_s42_result.json) |
| `ak2_triton_block_attnres_l4_bench` | Colab NVIDIA L4 | Fused persistent-CTA Triton BlockAttnRes kernel (rung15/triton_attnres.py): 1.5e-6 to 4.2e-6 fp32 CUDA parity, 6.3x faster standalone (36.6 vs 230.9 ms), cuts 68M A5 step overhead from +27.0% to +7.92% (21.1K vs 22.8K tok/s) and VRAM from 13.41 to 11.79 GiB (-1.62 GiB), projecting -13.7% steady wall-clock savings for A5. | [Results](../rung15/triton_attnres.py) |
