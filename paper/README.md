# AnchorKDA: Gated Value Residuals and Reference-Anchored Log-N Scaling for Hybrid Linear Attention

**Author:** Andrei Bucur (Independent Research) — `andrei.bucur.research@gmail.com` · ORCID: [0009-0007-3257-1579](https://orcid.org/0009-0007-3257-1579)

> **Empirical Technical Report** ([`paper/anchor_kda.pdf`](anchor_kda.pdf) / [`paper/anchor_kda.tex`](anchor_kda.tex)) — Controlled Three-Scale Study (`20M → 68M → 164M`), Stepwise & Bundled `2×2` Ablations, Plain-AdamW Comparison, Cross-Hybrid Transfer (`AnchorGDN` on local `Qwen-GDN`), Checkpoint Interventions, and Matched-Initialization `200M` Direct-Gradient Controls.

[KDA evidence review and practical limits](KDA_EVIDENCE.md) · [Research timeline](../lab/TIMELINE.md)

## Summary
Local 3:1 hybrid architectures combining linear-time delta-rule memory with sparse full softmax attention (`Kimi-KDA` + NoPE MLA, `Qwen-GDN` + NoPE Gated Attention) drastically reduce persistent inference state relative to full-MHA Transformers (`48.6 MiB` vs `576.0 MiB` at `68M` / `16K`, `B=1`), but still degrade under `4×–16×` context extrapolation.

**`AnchorKDA`** (and **`AnchorGDN`**) is a **~25-line augmentation** (`+0.026%` to `+0.062%` params across `20M–164M`, `0` extra persistent state, `-0.3%` to `-1.2%` training speed delta at `68M–164M`, native to `fla.ops.kda.chunk_kda` and `fla.ops.gated_delta_rule`) combining:
1. **Zero-Init Signed Token-Gated Cross-Layer `v_0` Value Residual** inside recurrent layers (`v = v_raw + tanh(W_v0 h + b_v0) * v0`, `W_v0 = 0, b_v0 = 0` at init; exact step-0 identity; complements RWKV-7, ResFormer, SATFormer, Cerruti et al., MGVR, and WhiteMatter)
2. **Per-Head Learnable Affine Log-Position Query Scaling** inside sparse NoPE attention layers (`+8 / +24 / +48` scalars at `20M / 68M / 164M`, `alpha_h = 0.5` linear coefficient at init)
3. **Experimental Negative-Eigenvalue Write-Rate Factor** (`beta = 2 * sigmoid(z) ∈ (0, 2)`, bias `-1.2`; measured `1.03% / 2.80% / 2.22%` writes `> 1.0` at step 0; removing it matches LM within `0.0019 bpb`)

---

## 1. Three-Scale Training Study (`20M → 68M → 164M`) & Plain-AdamW Check

![Three-Scale Training Study](figures/fig1_scaling_law.png)

*Metrics: corpus-average approximate `bpb` on `≥262K` held-out tokens/horizon (`N=256/64/32/16` chunks at `1K/4K/8K/16K`); conditional chunk paired `t`-statistics vs each group's `Kimi-KDA` reference (`kimi_kda_s42` for both `68M` Muon seeds); LAMBADA-OpenAI (500 items, word PPL; 2-seed geometric mean at `68M`: `713` vs `1,405`); HellaSwag (500 items, custom prompt).*

| Study / Opt | Model (Seed) | Code `1K` (`t`) | Code `4K` (`t`) | Code `8K` (`t`) | Code `16K` (`t`) | Eng `8K` (`t`) | LAMBADA (`500`) | HellaSwag | Speed / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`20M` / Muon** (`300M` tok) | `Kimi-KDA` (`s42`) | `0.7736` | `0.7603` | `0.7124` | `0.8621` | `1.2978` | `7.4%` (`8,122`) | `34.8%` | `164.4K` / `13.32 GiB` |
| | **`AnchorKDA` (`s42`)** | **`0.7653`** (`-8.7`) | **`0.7305`** (`-13.6`) | **`0.6424`** (`-16.1`) | **`0.7203`** (`-14.3`) | **`1.2485`** (`-19.2`) | **`9.8%`** (`5,367`) | **`35.0%`** | `165.4K` / `13.32 GiB` |
| **`68M` / Muon** (`1.0B` tok) | `Kimi-KDA` (`s42`, ref) | `0.6242` | `0.6049` | `0.5522` | `0.6614` | `1.1262` | `13.6%` (`1,322`) | `35.6%` | `99.5K` / `9.76 GiB` |
| | `Kimi-KDA` (`s137`) | `0.6250` (`+0.6`) | `0.6017` (`-1.6`) | `0.5506` (`-0.8`) | `0.6563` (`-1.4`) | `1.1245` (`-2.6`) | `14.4%` (`1,492`) | `35.0%` | `100.3K` / `9.76 GiB` |
| | **`AnchorKDA` (`s42`)** | **`0.6164`** (`-9.2`) | **`0.5819`** (`-12.3`) | **`0.5090`** (`-13.2`) | **`0.5730`** (`-11.0`) | **`1.0971`** (`-22.2`) | **`16.4%`** (`628`) | `34.0%` | `99.0K` / `9.77 GiB` |
| | **`AnchorKDA` (`s137`)** | `0.6167` (`-5.0`) | `0.5832` (`-9.1`) | `0.5136` (`-11.7`) | `0.5872` (`-9.7`) | `1.1027` (`-16.4`) | `15.6%` (`810`) | **`35.8%`** | `99.1K` / `9.77 GiB` |
| **`164M` / Muon** (`1.5B` tok) | `Kimi-KDA` (`s42`) | `0.5465` | `0.5274` | `0.4809` | `0.5729` | `1.0571` | `16.6%` (`548`) | **`37.6%`** | `41.3K` / `8.38 GiB` |
| | **`AnchorKDA` (`s42`)** | **`0.5394`** (`-9.1`) | **`0.5140`** (`-10.9`) | **`0.4587`** (`-9.4`) | **`0.5304`** (`-8.7`) | **`1.0349`** (`-20.4`) | **`21.0%`** (`295`) | `36.2%` | `41.2K` / `8.40 GiB` |
| **`68M` / AdamW** (`80M` tok) | `Kimi-KDA` (`s42`) | `0.8574` | `0.8272` | `0.7460` | `0.8627` | `1.3432` | `4.0%` (`15,944`) | **`31.6%`** | `85.1K` / `9.88 GiB` |
| | **`AnchorKDA` (`s42`)** | **`0.8330`** (`-21.5`) | **`0.7998`** (`-14.9`) | **`0.7088`** (`-14.6`) | **`0.7970`** (`-11.6`) | **`1.3137`** (`-26.8`) | **`8.2%`** (`6,908`) | `31.0%` | `92.2K` / `9.89 GiB` |

---

## 2. 68M 1.0B-Token Architecture Showdown & Cross-Hybrid Transfer (`AnchorGDN`)

![68M Architecture Showdown](figures/fig2_68m_showdown_pareto.png)

- **Same-pod Stage 3 peers (`1.0B` tok) & RoPE+YaRN Transformer++ follow-up ([`rope_tf_1b.json`](rope_tf_1b.json)):** `AnchorKDA` (`s42`/`s137`) outperforms our local `Kimi-KDA`, `Qwen-GDN`, unextended `Transformer++ NoPE`, and a param-matched `68M` `1.0B`-token **Transformer++ (RoPE + YaRN)** baseline (`0.6352` Code 1K, `0.5815` Code 8K, `0.6734` Code 16K, `1.1458` Eng 8K with YaRN; `1.5829` Code 16K native RoPE; `70.93` WT-103 PPL; `15.45%` full LAMBADA; `576.0 MiB` 16K state vs `48.6 MiB`) across `1K–16K` Code, `1K–8K` English, leak-free single-doc `16K` (`-0.0756 bpb` Code / `-0.0568 bpb` Eng), and OOD zero-shot suites. On the lightweight 16-batch `1K` code training curve, `AnchorKDA s42` matches the final curve loss of `Transformer++ NoPE` at `$1.66` (`666M` tok), `Qwen-GDN` at `$2.10` (`842M` tok), and `Kimi-KDA` at `$2.20` (`881M` tok).
- **Cross-hybrid transfer (`AnchorGDN` on local `Qwen-GDN`):**
  - **Full `68M @ 1.0B` (separate RTX 4090 host):** `-0.0062 / -0.0345 / -0.0767 / -0.1215 bpb` across `1K/4K/8K/16K` Code (`0.8194 → 0.6979`) and `-0.0073 / -0.0224 / -0.0395 bpb` across `1K/4K/8K` English, with `1,500 → 1,383` LAMBADA word PPL and identical `144.6 MiB` `16K` state. Post-`1B` 150-step `S_3` probe (`N=256`): `34.8% / 33.6% / 24.2%` (`L=16/32/64`) vs `Qwen-GDN` `16.8% / 14.5% / 13.7%` *(note: `34.8%` is within `±1 SE` of the `33.3%` parity-only ceiling)*.
  - **Same-pod matched `80M` pair:** `AnchorGDN` beats `Qwen-GDN` on **7/7** horizons (`t = -10.8` to `-22.2`, `100%` chunk win rate at `8K/16K` Code and `4K/8K` English) at `82.2K` vs `81.2K` tok/s (`+1.2%`) and `9.00` vs `8.99 GiB` VRAM.

---

## 3. Controlled 68M Ablations (`40M` tok on A40)

![Controlled 68M Ablations](figures/fig3_ablation_and_adamw.png)

- **Standalone `beta ∈ (0, 2)` (`02`) degrades `4K/8K/16K` Code LM** by `+0.0034 / +0.0121 / +0.0184 bpb` (`t = +5.8` at `16K`).
- **Bundled `v_0 + Log-N` drives the `-0.0731 bpb` `16K` LM gain** (`04`; note Stage-2 `02 → 03` carried an initialization RNG-shift confound disclosed below and resolved via 3-seed matched-init training in Section 4), while `04` reaches `39.1%` at `L=64` on the 120-step `S_3` probe vs `14.1%` baseline (`01`), `14.1%` (`02`), and `13.7%` (`08`, separate session; 6-way chance = `16.7%`, parity-only ceiling = `33.3%`).
- **LR check (`06/07`):** Against `Kimi-KDA`'s `1.5×` LR (`07`, upper boundary of the 3-point sweep), `AnchorKDA` at `1.0×` still leads by `-0.0672 bpb` at `16K`.

---

## 4. Causal Interventions, Identical-Target `16K` Decomposition, Direct FP32 Entropy & Full LAMBADA (`N = 5,153`)

![Causal Decomposition, Entropy and Full LAMBADA](figures/fig5_tier_a_causal.png)

All causal analyses in [`tier_a_results.json`](tier_a_results.json) (`paper/tier_a_causal_suite.py`) run strictly on the five intact, SHA-256-verified checkpoints on disk:
- **Identical-target evaluation.** At 164M on 16K code, fixed Log-N improves Kimi-KDA from 0.6129 to 0.5385 bpb. AnchorKDA scores 0.5626 with learned scaling and 0.5249 with the same fixed rule. Replacement changes in-range scaling too. At 68M, 1K code loss rises from 0.5459 to 0.5502. Changing only positions beyond 1K preserves the original 1K scores. The 164M code difference under common fixed scaling has a paired 95% interval of [−0.0303, +0.0020] bpb over ten spans.
- **Three-seed matched-init 200M gradient, gate-sign & RWKV-7 convex study.** Static mean and signed RMS gates increase 8K code loss in all three trained checkpoints. Across three independent `68M` seeds (`42, 137, 2026`, `200M` tokens, [`option_b_results.json`](option_b_results.json), [`convex_200m.json`](convex_200m.json), [`v0_mechanism_200m.json`](v0_mechanism_200m.json) & §8–§9 of [`anchor_kda.tex`](anchor_kda.tex)), adding the signed `v_0` gate alone cut average 1K loss by **1.53%** (`1.01156 → 0.99609 bpb`, `3/3` seeds), a freshly trained static gate recovered **61.8%** (`1.00200`), **RWKV-7's exact `[0,1]` convex interpolation (`C01–C03`)** recovered **68.6%** (`1.00095`, trailing signed `tanh` on `3/3` seeds by `-0.00486 bpb` and failing to reduce Layer-0 anisotropy), a non-negative `half_tanh` gate recovered **74.4%** (`1.00005`, trailing signed `tanh` on all 3 seeds; unbounded ReLU similarly trailed signed `tanh` at `40M`), and blocking the direct gradient (`stopgrad`) eliminated the gain on all 3 seeds (`1.01281`). Across all 18 checkpoints, Layer-0 Roy–Vetterli effective rank correlates linearly with loss (`r = -0.964`, Figure 6). Short 5M-token switches at 40M and 195M confirmed that restoring the gradient's *direction* at fixed activation-gradient norm beats norm amplification alone across all four comparisons.
- **Full Official LAMBADA-OpenAI Test Split (`5,153` items):** `68M s137` improves `14.87% → 17.76%` (`+2.89 pp`, `95% CI [+2.10, +3.69]`, McNemar **`p = 2.27e-12`**, `1.88×` lower PPL); `164M s42` improves `19.12% → 22.12%` (`+3.01 pp`, `95% CI [+2.15, +3.88]`, McNemar **`p = 8.88e-12`**, `1.80×` lower PPL).

---

## 5. Activation Traces, `v_0` Vector Geometry & Artifact Provenance

![Descriptive Activation Traces](figures/fig4_mechanisms.png)

All traces in [`mechanism_analysis.json`](mechanism_analysis.json) are generated strictly from the **intact, SHA-256-verified checkpoints** on disk (`nexus7_s137_final.pt`: `8190d5dcbcd9`, `c2_150m_nexus7_final.pt`: `fa773daa0f1c`, `anchor_gdn_s42_final.pt`: `83ad9a6d9c3e`) on the first `1,536` tokens of `rung2_gpu/gold_eval.py` and a `208`-token synthetic paragraph repeated `4×` (truncated to `768` tokens), plus calibration-split `v_0` vector geometry (`tier_a_results.json`):
- **Signed value updates.** The 164M layer-12 residual has a negative normalized cross term (−0.131) while squared magnitude increases by 32.9% on average over eight calibration spans. See [the geometry check](geometry_check.json).
- Code-probe mean `beta > 1.0`: `60.1%` (`68M s137`), `61.6%` (`164M`), `27.3%` (`AnchorGDN s42`), vs measured step-0 init `1.03% / 2.80% / 2.22%` (`1.86%` for `AnchorGDN`, `paper/mechanism_analysis.json`).
- Per-head `logn_alpha` spread: `[0.15, 0.98]` (`68M s137`), `[-0.33, 0.93]` (`164M`), `[-0.19, 0.96]` (`AnchorGDN s42`).

### Honest Negative Results & Provenance Disclosure
- **HellaSwag (500 items, custom prompt):** Observed differences were small relative to marginal item-level SEs (`~2.1%`).
- **Two-shot NIAH (`4K–16K`):** Near-`0%` exact greedy match on most base checkpoints (high seed variance: `s137` reached `50.0% / 32.2% / 14.4% / 3.3%`, `s42` reached `7.8% / 1.1% / 0% / 0%`). At `164M`, `Kimi-KDA` had lower copy/overwrite NLL at `4K` & `8K` and higher `1K` overwrite exact match (`23.3%` vs `13.3%`).
- **Eager decode latency, fast inference & Stage-2 RNG-shift:** Uncompiled 16-step `B=1` RTX 4090 decode ran at `151–154` vs `165–175 tok/s` for unmodified `Kimi-KDA`; [`fast_decode.py`](../fast_decode.py) ([`decode_bench_cuda.json`](decode_bench_cuda.json) on RTX 4090 `bf16` and [`decode_bench.json`](decode_bench.json) on Apple M1 MPS) closes this eager overhead with `0` extra state bytes (`fused_0byte`) and sustains flat batched (`B=16`) `16K` throughput of **`2,830.4 tok/s`** at `164M` (**`5.14×`** over eager) and **`3,263.2 tok/s`** at `68M` (**`2.93×`** over eager) via exact scalar-factored QK-Norm MLA absorption (`fused_absorbed`, FP32 parity `≤ 2.77e-5`, `+3.0%` state). Stage-2 `02→03` shifted 102 shared initial weights via `nn.Linear` RNG draw before `.zero_()` (corrected for future runs by isolating optional projections inside both recurrent block constructors).
- **Checkpoint provenance:** Six intact `bf16` final checkpoints (`kimi_kda_s137`, `nexus7_s137`, `c1_150m_kimi`, `c2_150m_nexus7`, `anchor_gdn_s42`, and `transformer_rope_s42` [`3c194ef597dc`]) and all Stage 2–5, Tier-A, and Phase 1–2 JSONs (including `C01–C03` [`147dcc2a947c`, `e26fdcf65986`, `99d613e79d9b`]) are preserved. Four Stage-3 `s42` local checkpoint files were inadvertently overwritten by a dry-run test bug prior to archival (now guarded in both `run_stage3_chinchilla.py` and `run_stage4_scaling.py`).

## Reproducing the checkpoint study

The CUDA evaluation used one NVIDIA RTX 4090, PyTorch FP32 without FLA, and the five checkpoints above. Run `python3 -m paper.tier_a_causal_suite --device cuda` from the repository root with PyTorch, NumPy, SciPy, tiktoken, datasets and einops. The suite writes a fresh `paper/tier_a_rerun.json` and refuses to overwrite an existing file. Use `python3 paper/audit_tier_a.py paper/tier_a_rerun.json` before promoting a new run. The saved source and cache hashes identify the inputs used for this report. Streaming dataset revisions can change.

The earlier within-block shuffle could use future gate values. We removed it. The replacement controls use lagged or past-only gates, or gates from one disjoint calibration sequence per domain. The donor trace is independent of the evaluated sequence. These interventions measure dependence after training. The [matched training plan](../rung2_gpu/TIER_B.md) is a separate follow-up.

## Follow-up experiments on training feedback

The [lab timeline](../lab/TIMELINE.md) collects positive and negative results. The [matched decay comparison](archive_probes/DECAY_RESULTS.md) tests whether a shared or channel-specific forgetting rate changes the effect of restoring feedback.

The [prior-work review](FEEDBACK_PRIOR_WORK.md) distinguishes established value reuse from the training question. The [200M KDA study](RESULTS_200M.md) isolates the direct gradient through the reused value. The [small-model screen](archive_probes/TRANSFER_RESULTS.md) tests transfer to two architectures. The [timing experiment](archive_probes/TIMING_RESULTS.md) tests early, late and adaptive feedback on six new seeds. These are separate follow-ups to the technical report.

## Reproducing Tables & Figures
```bash
# Works on any fresh GitHub clone (uses committed JSON logs; no GPU or .pt checkpoints required)
pytest -v tests/
python3 paper/audit_tier_a.py
python3 paper/paired_controls.py
python3 -m paper.overlap_audit --verify
python3 -m paper.v0_mechanism_200m --verify
python3 -m paper.factorial_2x2_200m --verify
python3 -m paper.convex_200m --verify
python3 -m paper.rope_tf_1b --verify
python3 paper/tier_tables.py --write
python3 paper/verify_tables.py
python3 paper/verify_feedback.py
python3 paper/make_figures.py
cd paper && tectonic anchor_kda.tex

# Optional: re-extract traces & verify local .pt checkpoint SHA-256s (requires archived local checkpoints)
python3 paper/analyze_mechanisms.py
python3 -m paper.check_geometry
python3 paper/verify_tables.py --require-checkpoints
```

## Archived Companion Studies (Value Reuse, Steering, Repair & Replay)

[Learning to rely on an early value in a recurrent language model](../output/pdf/feedback_and_value_reuse.pdf) is a companion draft. The [study record](archive_probes/ROUTE_RESULTS.md) and [supplementary tables](archive_probes/ROUTE_TABLES.md) cover training feedback, deletion at inference, equal-distance edits, clipping and training-archive overlap.

[Expanded 22-page draft](../output/pdf/feedback_and_value_reuse_expanded.pdf) · [Study record](archive_probes/REUSE_RESULTS.md) · [Supplementary tables](archive_probes/REUSE_TABLES.md). The follow-up measures which layers and local tokens drive the earlier result, tests reliance on eight new small KDA hybrid pairs and evaluates two strategies for weakening the shortcut. A current-token-only training test passed its quality criteria on both small-model panels. The third 68M pair for this archived companion draft remains separate from the 3-seed main KDA study above. Build the optional offline review zip locally with `python3 paper/archive_probes/reviewer_package.py`.

[Fixed token controls](archive_probes/CODEBOOK_RESULTS.md) add 32 matched fits. Frozen token codes showed no clear advantage over one fixed vector. Blocking direct feedback passed the first panel's quality rule and failed on the second. The live shortcut showed more consistent sensitivity to removal across both panels.

[Prediction changes and curvature](archive_probes/CHOICE_RESULTS.md) · [Supplementary tables](archive_probes/CHOICE_TABLES.md). Pages 11–12 report a 3.47 percentage point extra accuracy drop after deleting the shared value under full feedback. The intact advantage was 0.39 points. A separate test found no clear growth of this difference in deletion sensitivity between 40M and 200M training tokens.

[Controlling reliance](archive_probes/STEER_RESULTS.md) · [Paired tables](archive_probes/STEER_TABLES.md). Pages 13–15 cover 72 small-model fits across 16 new starts. The gate penalty reversed the preferred site on two panels, with no reliable selective adaptation or preservation of quality in both directions.

### Frozen model repair

[Results](archive_probes/REPAIR_RESULTS.md) · [Full tables](archive_probes/REPAIR_TABLES.md) · [Matched training control](archive_probes/REPAIR_PRACTICE.md) · [Paper, pp. 16–18](../output/pdf/feedback_and_value_reuse_expanded.pdf)

On 16 small recurrent hybrids we removed one of two shared inputs and updated only the survivor. The adapter trained on true labels beat imitation on held-out loss for every teacher in both directions. No setting demonstrated full replacement. The follow-up measures how much of the gain is available from the same training with both inputs present.

### Does training longer change recovery?

[Study](archive_probes/REPAIR_AGE_RESULTS.md) · [Tables](archive_probes/REPAIR_AGE_TABLES.md) · [Manuscript, p. 19](../output/pdf/feedback_and_value_reuse_expanded.pdf)

We continued the same eight models from 240 to 960 updates and repeated the three matrix comparisons. Ordinary gains showed no clear decline as the models improved. Removing one input raised average loss by 0.01214 bits per byte at step 240 and by 0.02948 at step 960, a factor of 2.43. At step 960, practicing with the input missing saved an extra 0.00293 bits per byte. After restoration it trailed ordinary training by 0.00103. Label repair still left a gap of 0.01663 to the intact teacher.

### Does the choice of replay examples matter?

[Results](archive_probes/REPLAY_RESULTS.md) · [Tables](archive_probes/REPLAY_TABLES.md) · [Paper, pp. 20–21](../output/pdf/feedback_and_value_reuse_expanded.pdf)

At step 960, all eight models recovered less with the last 64 batches than with the first 64. The mean loss saving fell by 0.00128 bits per byte, about 10% of the original repair gain. Ordinary training also lost ground. With the texts fixed across checkpoints, the change in relative repair benefit was close to zero and its interval included both signs.

## Citation & License
```bibtex
@misc{bucur2026anchorkda,
  title         = {AnchorKDA: Gated Value Residuals and Reference-Anchored Log-N Scaling for Hybrid Linear Attention},
  author        = {Andrei Bucur},
  year          = {2026},
  howpublished  = {Preprint, \url{https://github.com/AndreiBucur/anchor-kda}},
  note          = {ORCID: 0009-0007-3257-1579}
}
```
- **Code:** [Apache License 2.0](../LICENSE) · **Paper & Figures:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
