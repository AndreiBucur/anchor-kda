# AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?

**Author:** Andrei Bucur (Independent Research) — `andrei.bucur.research@gmail.com` · ORCID: [0009-0007-3257-1579](https://orcid.org/0009-0007-3257-1579)

[Paper PDF](anchor_kda.pdf) · [LaTeX source](anchor_kda.tex) · [Evidence review](KDA_EVIDENCE.md) · [3-min explainer](../EXPLAINER.md) · [Research timeline](../lab/TIMELINE.md) · [Historical audit (6533737)](../output/audit-6533737/README.md) · [Post-fix replay (b028f95)](../output/revision-b028f95/README.md)

## Core matched study (68M parameters, 200M tokens)

The primary comparison uses a 68M-parameter hybrid trained for 200M tokens. Mean loss was **1.01156** bits per byte for the baseline, **0.99609** with signed reuse and **1.01281** with the direct gradient through the copy blocked. The [training curves](figures/trajectory.png) show why the time of measurement matters. These runs stopped at 91.84% of peak learning rate.

[Study protocol](CONTINUATION_200M.md) · [Per-seed results](KDA_EVIDENCE.md) · [Run the offline checks](#reproduce-the-checks) · [Training code](../rung2_gpu/README.md)

## Evidence index

| Question | Committed evidence | Interpretation & scope limits |
|---|---|---|
| Does the direct gradient matter? | [Training arms](option_b_results.json), [short branches](continuation_results.json), [convex control](convex_200m.json), [training trajectories](trajectory.json) | Detached reuse helps early and fades to `+1.24e-3` bpb vs. base at 200M while the gate stays trainable. Short 5M-token branches favor restoring activation-gradient direction over ordinary norm alone (before Muon orthogonalization / accumulation). Truncated 1B LR schedule (`91.84%` peak). Convex control initializes at `5%` reuse. |
| Is the gain sensitive to train/val overlap? | [Exact stride-1 scan](overlap_audit_exact.json), [replayed batches](../output/audit-6533737/sampled.json), [filtered estimates](../output/audit-6533737/filtered.json), [legacy strided scan](overlap_audit.json) | `87` Python and `2` English target windows (`119` / `5` full windows) had exact 129-token hits in the 1.01B-token reference archive (`968125289c2a`). Signed gain holds at `−1.557%` (archive-target), `−1.563%` (archive-full), and `−1.535%` (sampled-target). Does not exclude shorter/semantic overlap or cover the 1.515B-token 164M pool. |
| What survives at 16K context? | [Validation-only 16K](clean_validation_16k.json), [2×2 factorial](factorial_2x2_200m.json), [archived 16K pools](clean_single_doc_68m_164m.json), [200M 16K](clean_single_doc_200m_base_signed.json), [overlap review](../output/audit-6533737/evaluation.md) | Common fixed Log-N narrows raw gaps and beats learned slopes on 164M code. On strictly validation-only docs with zero exact 129-token archive hits (`n = 18` Python, `n = 7` English) and matched-short 3-donor foreign prefixes (final `1,025` tokens intact), The 200M signed model has better 1K scores and a smaller penalty for unrelated prefixes. This leaves semantic extraction beyond 1K unresolved. Small English `n = 7`, donor reuse, no `16K < 1K` CI `< 0`, uncertain 164M Python gap. |
| Do gates cancel redundant values? | [Original geometry](v0_mechanism_200m.json), [centered head analysis](../output/audit-6533737/heads.json) | Subtracting head means weakens signed gate–alignment correlation from `−0.1552` to `−0.0517`. Effective-rank correlation (`−0.964` across 6 arm means; `−0.390` within arms) is purely descriptive. |
| What happens in longer runs & zero-shot tests? | [68M 1B](../rung2_gpu/stage3_chinchilla_results.json), [20M/164M](../rung2_gpu/stage4_scaling_results.json), [GDN](../rung2_gpu/stage5_qwen_anchor_results.json), [RoPE control](rope_tf_1b.json), [40M ablation](../rung2_gpu/stage2_ablation_results.json), [Tier A](tier_a_results.json), [LAMBADA slices](preflight_slices.json), [external tasks](zeroshot_eval.json) | Historical runs bundle signed gates, learned Log-N, and `β ∈ (0, 2)` without guaranteed matched init. Full 5,153-item LAMBADA gains (`+149` at 68M, `+155` at 164M) are **~97% repeated words already in context** (`+145` / `+151`; `+4` unseen each). HellaSwag uses custom prompts; no repeatable training-dollar saving to a quality target. |
| Does it retrieve exact answers? | [Bundled SWLA NIAH](swla_niah.json), [200M signed-only SWLA NIAH](swla_niah_200m_signed.json) | At 16K under SWLA with fixed scaling, baseline had 0, 0 and 5 hits per 90 prompts. Signed had none. Training-free SWLA resets worsen 200M signed-only NLL across `3/3` seeds at 4K and 16K. Comparing Signed with baseline under the same SWLA rule at 16K gives NLL differences of `+2.825`, `+0.085` and `+2.567` nats. |
| How fast is absorbed decoding? | [Revised L4 benchmark](decode_bench_cuda_v2.json), [benchmark script](decode_bench.py), [post-fix replay](../output/revision-b028f95/README.md), [withdrawn RTX 4090 peaks](decode_bench_cuda.json), [MPS](decode_bench.json) | On L4 `bf16` (`B = 16`, `16K`), `fused_absorbed` cuts unconfounded steady-decode peak allocated VRAM by `63.2%` (68M) / `56.2%` (164M) and speeds up AnchorKDA `3.13×` / `4.69×`. Shared speedup (baseline is faster); synthetic tiled 1K prefill; random-token `bf16` validation (`95.4%` absorbed greedy match); `164M B = 1` steady VRAM `+10.6%` from weight duplication; higher transient `cache_conversion` peak (`1,515.5` / `2,875.5 MiB`). |

## Historical audit status (`output/audit-6533737`)

The pre-revision review ([`../output/audit-6533737/README.md`](../output/audit-6533737/README.md), commit `6533737`) is preserved intact as a historical record:

- **Resolved:** Exhaustive stride-1 exact 129-token overlap audit and sampled-batch replay (`overlap_audit_exact.json`, `filtered.json`); FP16 RMSNorm and CPU scalar GDN numerical fixes + tests (`tests/test_anchor_numerics.py`, `../output/revision-b028f95/README.md`); strictly validation-only 16K pool with matched-short 3-donor foreign-prefix control (`clean_validation_16k.json`); 3-seed 200M signed-only SWLA NIAH negative check (`swla_niah_200m_signed.json`); replacement unconfounded L4 `bf16` decode memory and timed-dtype validation benchmark (`decode_bench_cuda_v2.json`, legacy RTX 4090 peak memory withdrawn); factorial CI sign fix, convex step-zero disclosure, within-head centered gate correlation, truncated 1B LR schedule disclosure (`6,103 / 30,517`, `91.84%` peak), detached early-help/fade trajectory framing, and ~97% repeated-word LAMBADA breakdown.
- **Outstanding:** No full LR cooldown for the 200M matched arms; external raw data/weights and two unverified short-run checkpoints (`B13`, `B16` archived summaries only); incomplete 164M 1.515B-token archive coverage and shorter/semantic overlap unscreened; small strict English validation sample (`n = 7`) with donor reuse; natural-text `bf16` absorbed-decode parity and real 16K prefill latency untested; no repeatable cost-to-target saving, exact retrieval fix, or downstream software-task win.

## Reproduce the checks

Run these commands from the repository root in a fresh checkout.

```bash
python3 -m pip install -e ".[dev]"
bash scripts/verify_paper.sh
python3 -m pytest -q tests/
python3 paper/trajectory.py --verify
```

`scripts/verify_paper.sh` checks ordered LaTeX table rows and headings, selected prose, paired comparisons, Level 1 committed outputs (`python3 -m paper.level1_eval --verify`), and archived study summaries to catch transcription errors. Regenerating raw scores requires external weights, data, and training logs. We omit the unarchived RoPE training speed and keep its full-split LAMBADA result separate from the 500-item screen. The stricter command `bash scripts/verify_paper.sh --require-checkpoints` requires five local Tier A checkpoint files (the sixth long-run checkpoint, RoPE, resides in a separate archive). Of `26` short-run weight files, `24` were locally verified; `B13` and `B16` have archived results only.

```bash
python3 paper/trajectory.py --plot
(cd paper && tectonic anchor_kda.tex)
```

To build the release, run `python3 paper/package_review.py` with Tectonic installed. It compiles the source archive in a clean directory, verifies the extracted review package without model weights, then writes `paper/anchor_kda.pdf`, `paper/arxiv_anchor_kda.tar.gz` and `output/anchor_kda_review.zip`. Only the PDF is tracked.

## Rebuild or extend the evaluation

- **LAMBADA strata.** [The item masks](lambada_groups.json) list zero-based indices for unseen targets, embedded newlines and duplicate entries. The table check uses the archived hit vectors and re-derives the masks whenever the original ordered LAMBADA cache is present. The original source text is external. [The item analysis](preflight_slices.py) also computes within-answer comparisons.
- **Training curves.** The offline check recomputes 27 vectors per domain at the three common evaluation ages and checks the endpoint against the matched study. With the original local training logs, `python3 paper/trajectory.py --extract` rebuilds [the per-window file](trajectory.json).

- **Overlap & mechanism rebuilds:** The [audit reproduction guide](../output/audit-6533737/reproduce.md) lists external inputs. With local arrays and a C compiler, `python3 -m paper.overlap_audit --rebuild` regenerates the exhaustive exact 129-token report against the 1.01B-token reference archive. Fresh mechanism runs verify input hashes against the exhaustive mask and write `v0_mechanism_200m_exact.json`; historical records retain their own inputs.
- **Validation-only 16K pool & 200M SWLA NIAH:** The [original single-doc file](clean_single_doc_68m_164m.json) contains two archive-matched prefixes, zero target matches, and 13 supplemental English rows of unverified split membership; [new pool construction](clean_long_eval.py) enforces the training split rule, scans every start, preserves the final `1,025` tokens, and averages three other documents in cyclic order, reusing donors across targets (use `legacy_foreign_control=True` only to replay the original intervention). Committed L4 outputs live in [clean_validation_16k.json](clean_validation_16k.json) and [swla_niah_200m_signed.json](swla_niah_200m_signed.json), verified offline via `python3 -m paper.level1_eval --verify`.
- **Numerical replay & revised decode benchmark:** The [post-fix replay](../output/revision-b028f95/README.md) checks two trained checkpoints on CPU/MPS after the FP16 RMSNorm and GDN fixes. The [revised benchmark](decode_bench.py) requires a fresh `--out` path, separates setup/conversion from steady-decode peaks, and validates timed-precision outputs. Its committed NVIDIA L4 `bf16` run ([`decode_bench_cuda_v2.json`](decode_bench_cuda_v2.json)) replaces the withdrawn RTX 4090 peak-memory comparison while retaining synthetic tiled 1K prefill and random-token `bf16` validation caveats.
- **Archived studies:** [`archive_probes/`](archive_probes/) documents earlier exploratory experiments; read alongside dated corrections in [`../lab/TIMELINE.md`](../lab/TIMELINE.md).

## Follow-up experiments on training feedback

The [lab timeline](../lab/TIMELINE.md) collects positive and negative results. Companion records include the [matched decay comparison](archive_probes/DECAY_RESULTS.md), [prior-work review](FEEDBACK_PRIOR_WORK.md), [200M KDA continuation note](RESULTS_200M.md), [small-model transfer screen](archive_probes/TRANSFER_RESULTS.md), and [feedback timing study](archive_probes/TIMING_RESULTS.md).

## Archived Companion Studies (Value Reuse, Steering, Repair & Replay)

- [Learning to rely on an early value in a recurrent language model](../output/pdf/feedback_and_value_reuse.pdf) · [Study record](archive_probes/ROUTE_RESULTS.md) · [Supplementary tables](archive_probes/ROUTE_TABLES.md)
- [Expanded companion draft](../output/pdf/feedback_and_value_reuse_expanded.pdf) · [Reuse study](archive_probes/REUSE_RESULTS.md) · [Reuse tables](archive_probes/REUSE_TABLES.md) (build optional offline review zip locally with `python3 paper/archive_probes/reviewer_package.py`)
- [Fixed token controls](archive_probes/CODEBOOK_RESULTS.md) · [Prediction changes & curvature](archive_probes/CHOICE_RESULTS.md) ([tables](archive_probes/CHOICE_TABLES.md)) · [Controlling reliance](archive_probes/STEER_RESULTS.md) ([tables](archive_probes/STEER_TABLES.md))
- **Frozen model repair, age, and replay:** [Repair](archive_probes/REPAIR_RESULTS.md) ([tables](archive_probes/REPAIR_TABLES.md), [control](archive_probes/REPAIR_PRACTICE.md)) · [Training longer](archive_probes/REPAIR_AGE_RESULTS.md) ([tables](archive_probes/REPAIR_AGE_TABLES.md)) · [Replay selection](archive_probes/REPLAY_RESULTS.md) ([tables](archive_probes/REPLAY_TABLES.md))

## Citation & License

```bibtex
@misc{bucur2026anchorkda,
  title         = {AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?},
  author        = {Andrei Bucur},
  year          = {2026},
  howpublished  = {Preprint, \url{https://github.com/AndreiBucur/anchor-kda}},
  note          = {ORCID: 0009-0007-3257-1579}
}
```

- **Code:** [Apache License 2.0](../LICENSE) · **Paper & Figures:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
