# AnchorKDA: Reviewer Guide & Evidence Index

**Paper:** *AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?*  
**Author:** Andrei Bucur (Independent Research) — `andrei.bucur.research@gmail.com` · ORCID: [0009-0007-3257-1579](https://orcid.org/0009-0007-3257-1579)

**Read:** [Paper PDF](anchor_kda.pdf) · [LaTeX source](anchor_kda.tex) · [Detailed evidence & limits](KDA_EVIDENCE.md) · [3-min explainer](../EXPLAINER.md) · [Research timeline](../lab/TIMELINE.md)  
**Audit trail:** [Original historical audit (6533737)](../output/audit-6533737/README.md) · [Post-fix numerical replay (b028f95)](../output/revision-b028f95/README.md)

**On this page:** [Core finding](#core-matched-study-68m-parameters-200m-tokens) · [Evidence index](#evidence-index) · [Audit vs. revised status](#original-historical-audit-vs-revised-findings) · [Offline checks & build](#reproduce-the-checks) · [Rebuild analyses](#rebuild-or-extend-individual-analyses) · [Companion archives](#companion-and-archived-studies)

---

## Core matched study (68M parameters, 200M tokens)

The primary comparison trains three matched 68M-parameter KDA–MLA seeds for 200M tokens with identical shared-weight hashes, batch streams, and learning-rate schedules (ordinary `β ∈ (0, 1)`, no Log-N):

| Arm (200M tokens) | Mean 1K loss (bpb ↓) | Δ vs. baseline | Note |
|---|---:|---:|---|
| Baseline KDA | 1.01156 | — | No `v_0` copy |
| Detached (`stopgrad`) | 1.01281 | +0.00124 | Helps early, fades by 200M |
| **Signed reuse (`tanh`)** | **0.99609** | **−0.01548 (−1.53%)** | Wins both domains on `3/3` seeds |

- **Main training caveat:** Runs stop at step `6,103 / 30,517` of a 1B-token cosine schedule (**`91.84%` of peak LR**). Persistence after full learning-rate cooldown is untested.
- **Figure 1:** [Training curves](figures/trajectory.png) (generated and verified by [`trajectory.py`](trajectory.py)) show why measurement age changes the detached comparison.

[Study protocol](CONTINUATION_200M.md) · [Per-seed tables & limits](KDA_EVIDENCE.md) · [Offline checks](#reproduce-the-checks) · [Training code](../rung2_gpu/README.md)

---

## Evidence index

Detailed breakdowns, per-seed tables, and full caveats live in [`KDA_EVIDENCE.md`](KDA_EVIDENCE.md).

### Primary matched study & post-revision checks

| Question | Committed files | Main takeaway & key limit |
|---|---|---|
| Does the direct gradient matter? | [200M arms](option_b_results.json), [short branches](continuation_results.json), [convex control](convex_200m.json), [trajectories](trajectory.json) | Detached reuse helps early and fades by 200M; 5M-token branches favor activation-gradient direction over norm alone. Truncated LR (`91.84%` peak); convex init uses `5%` reuse. ([§1](KDA_EVIDENCE.md#1-core-matched-study-68m-200m-tokens)) |
| Does train/val overlap explain it? | [Exact stride-1 scan](overlap_audit_exact.json), [replayed batches](../output/audit-6533737/sampled.json), [filtered metrics](../output/audit-6533737/filtered.json), [legacy scan](overlap_audit.json) | Signed reduction holds at `1.557%` (archive-target), `1.563%` (archive-full), and `1.535%` (sampled-target). Does not screen `<129`-token/semantic overlap or the 164M pool. ([§1](KDA_EVIDENCE.md#overlap-sensitivity-and-uncertainty)) |
| What survives at 16K context? | [Validation-only 16K](clean_validation_16k.json), [2×2 factorial](factorial_2x2_200m.json), [archived 16K pools](clean_single_doc_68m_164m.json), [200M 16K](clean_single_doc_200m_base_signed.json), [overlap review](../output/audit-6533737/evaluation.md) | Common fixed Log-N narrows raw gaps. On strict validation docs (`n = 18` Python, `n = 7` English), Signed lowers 1K loss and foreign-prefix penalty, but `>1K` semantic extraction is unresolved. ([§2](KDA_EVIDENCE.md#2-long-context-prediction-16k-and-exact-retrieval)) |
| Does it retrieve exact answers? | [200M signed-only SWLA NIAH](swla_niah_200m_signed.json), [bundled SWLA NIAH](swla_niah.json) | Negative result: at 16K with SWLA + fixed Log-N, baseline gets `0 / 0 / 5` hits per 90 prompts and Signed gets `0 / 0 / 0`; SWLA resets worsen Signed NLL on `3/3` seeds. ([§2](KDA_EVIDENCE.md#exact-retrieval-negative-result)) |
| Do gates cancel redundant values? | [Original geometry](v0_mechanism_200m.json), [centered head analysis](../output/audit-6533737/heads.json) | Exploratory only: centering head means drops signed gate–alignment correlation from `−0.1552` to `−0.0517`; rank correlation (`−0.964` across arms, `−0.390` within) is descriptive. ([§1](KDA_EVIDENCE.md#representation-probes-exploratory)) |

### Earlier bundled runs & serving benchmarks

| Question | Committed files | Main takeaway & key limit |
|---|---|---|
| Longer bundled runs & zero-shot | [68M 1B](../rung2_gpu/stage3_chinchilla_results.json), [20M/164M](../rung2_gpu/stage4_scaling_results.json), [GDN](../rung2_gpu/stage5_qwen_anchor_results.json), [RoPE](rope_tf_1b.json), [40M ablation](../rung2_gpu/stage2_ablation_results.json), [Tier A](tier_a_results.json), [LAMBADA slices](preflight_slices.json), [zero-shot](zeroshot_eval.json) | Older runs bundle signed `v_0`, learned Log-N, and `β ∈ (0, 2)` without guaranteed matched init. `~97%` of LAMBADA gains are words already in context; no repeatable cost-to-target saving. ([§3](KDA_EVIDENCE.md#3-earlier-bundled-runs-and-external-benchmarks)) |
| Absorbed decode speed & memory | [Revised L4 `bf16` bench](decode_bench_cuda_v2.json), [bench script](decode_bench.py), [post-fix replay](../output/revision-b028f95/README.md), [withdrawn 4090 peaks](decode_bench_cuda.json), [MPS](decode_bench.json) | L4 `bf16` (`B = 16, 16K`) cuts AnchorKDA steady VRAM `63.2%` / `56.2%` and speeds decode `3.13×` / `4.69×`, but baseline stays faster. Synthetic 1K prefill, random-token `bf16` check, higher transient conversion peak. ([§4](KDA_EVIDENCE.md#4-training-cost-and-revised-l4-decode-benchmark)) |

---

## Original historical audit vs. revised findings

Keep the two audit records distinct when reviewing this repository:

- **Original historical audit ([`output/audit-6533737`](../output/audit-6533737/README.md), commit `6533737`):** Preserved untouched as the pre-revision review. It confirmed the 68M 200M-token matched loss gain survived exhaustive overlap checks, while flagging incomplete strided overlap screening, FP16 RMSNorm and CPU scalar GDN numerical bugs, confounded RTX 4090 decode peak-memory measurements, and overstated mechanism, 16K, and LAMBADA claims.
- **Resolved in the current revision ([`output/revision-b028f95`](../output/revision-b028f95/README.md) + revised paper & benchmarks):**
  - Exhaustive stride-1 exact 129-token overlap scan (`overlap_audit_exact.json`) and replayed training-batch exclusions (`filtered.json`, `sampled.json`).
  - FP16 RMSNorm and CPU scalar GDN fixes, regression tests (`tests/test_anchor_numerics.py`), and post-fix CPU/MPS replay.
  - Strictly validation-only 16K pool with a matched-short 3-donor foreign-prefix control (`clean_validation_16k.json`).
  - 3-seed 200M signed-only SWLA NIAH negative check (`swla_niah_200m_signed.json`).
  - Unconfounded NVIDIA L4 `bf16` decode benchmark (`decode_bench_cuda_v2.json`); legacy RTX 4090 peak-memory comparison withdrawn.
  - Revised manuscript & Figure 1 (`trajectory.py`): fixed factorial CI signs, disclosed convex `5%` init, head-centered gate correlations, truncated 1B LR schedule (`91.84%` peak), detached early-help/fade framing, and `~97%` repeated-word LAMBADA breakdown.
- **Still open (not claimed):**
  - Full LR cooldown for the matched 200M arms.
  - External raw training data, model weights, and two unverified short-run checkpoints (`B13`, `B16` have archived summaries only).
  - 164M `1.515B`-token archive overlap coverage, plus shorter-than-129-token and semantic overlap.
  - Small strict validation English sample (`n = 7`) with donor reuse, and uncertain 164M fixed-Log-N Python gap.
  - Natural-text `bf16` absorbed-decode parity and real 16K prefill latency.
  - Repeatable cost-to-target training savings, exact retrieval recovery, and downstream software-task wins.

---

## Reproduce the checks

Run these offline commands from the repository root in a fresh checkout (Python 3.11+):

```bash
python3 -m pip install -e ".[dev]"
bash scripts/verify_paper.sh
python3 -m pytest -q tests/
python3 paper/trajectory.py --verify
```

**Scope of offline checks:** `scripts/verify_paper.sh` checks all 18 ordered LaTeX table rows and headings, selected prose, paired comparisons, Figure 1 trajectories, Level 1 committed outputs (`python3 -m paper.level1_eval --verify`), and archived summaries against committed JSONs. It catches transcription drift without retraining or rescoring checkpoints; regenerating raw scores requires external data, weights, and training logs.

**Checkpoint provenance:**
- `bash scripts/verify_paper.sh --require-checkpoints` verifies five local Tier A `.pt` files under `rung2_gpu/`; the sixth long-run checkpoint (RoPE) lives in a separate external archive (its training speed is omitted and its full-split LAMBADA score is kept separate from the 500-item screen).
- Of `26` short-run weight files, `24` were locally verified; `B13` and `B16` have archived summaries only.

**Redraw Figure 1 and compile the PDF:**

```bash
python3 paper/trajectory.py --plot
(cd paper && tectonic anchor_kda.tex)
```

Current Figure 1 (`paper/figures/trajectory.png`) is generated exclusively by `paper/trajectory.py`. To build release packages (requires Tectonic), run `python3 paper/package_review.py`: it compiles the source tarball in a clean directory, verifies the extracted review bundle without weights, and writes `paper/anchor_kda.pdf` (tracked), `paper/arxiv_anchor_kda.tar.gz`, and `output/anchor_kda_review.zip`.

---

## Rebuild or extend individual analyses

- **Training curves (Figure 1):** `python3 paper/trajectory.py --verify` recomputes 27 per-window vectors per domain at the three common ages and matches the 200M endpoint. With local training logs, `python3 paper/trajectory.py --extract` rebuilds [`trajectory.json`](trajectory.json).
- **Overlap & mechanism rebuilds:** Follow the [audit reproduction guide](../output/audit-6533737/reproduce.md) for external inputs. With local token arrays and a C compiler, `python3 -m paper.overlap_audit --rebuild` regenerates [`overlap_audit_exact.json`](overlap_audit_exact.json) against the 1.01B-token reference archive. Fresh mechanism runs verify input hashes against the exhaustive mask and write `v0_mechanism_200m_exact.json` (historical records keep their original inputs).
- **Validation-only 16K pool & 200M SWLA NIAH:** The [older single-doc file](clean_single_doc_68m_164m.json) contains 2 archive-matched prefixes, 0 target matches, and 13 supplemental English rows of unverified split membership. [`clean_long_eval.py`](clean_long_eval.py) enforces the training split rule, scans every start, preserves the final `1,025` tokens, and averages three cyclic donors (reusing donors across targets; pass `legacy_foreign_control=True` only to replay the older intervention). Committed L4 outputs live in [`clean_validation_16k.json`](clean_validation_16k.json) and [`swla_niah_200m_signed.json`](swla_niah_200m_signed.json) (`python3 -m paper.level1_eval --verify`).
- **LAMBADA strata:** [`lambada_groups.json`](lambada_groups.json) lists zero-based masks for unseen targets, embedded newlines, and duplicates; [`preflight_slices.py`](preflight_slices.py) computes subgroup and within-answer contrasts. Source text is external; masks are re-derived whenever the ordered LAMBADA cache is present.
- **Numerical replay & revised decode benchmark:** The [post-fix replay](../output/revision-b028f95/README.md) checks two trained checkpoints on CPU/MPS after the FP16 RMSNorm and GDN fixes. [`decode_bench.py`](decode_bench.py) requires a fresh `--out` path, separates setup/conversion from steady-decode peaks, and checks timed-dtype outputs. Its committed L4 `bf16` run ([`decode_bench_cuda_v2.json`](decode_bench_cuda_v2.json)) replaces the withdrawn RTX 4090 peak-memory comparison ([`decode_bench_cuda.json`](decode_bench_cuda.json)).

---

## Companion and archived studies

These records document exploratory follow-ups separate from the main paper; read alongside dated corrections in [`../lab/TIMELINE.md`](../lab/TIMELINE.md).

- **Training-feedback notes:** [Prior-work review](FEEDBACK_PRIOR_WORK.md) · [200M KDA continuation note](RESULTS_200M.md) · [Matched decay comparison](archive_probes/DECAY_RESULTS.md) · [Small-model transfer screen](archive_probes/TRANSFER_RESULTS.md) · [Feedback timing study](archive_probes/TIMING_RESULTS.md)
- **Archived value-reuse, steering, repair & replay studies (`archive_probes/`):**
  - [Learning to rely on an early value in a recurrent language model](../output/pdf/feedback_and_value_reuse.pdf) · [Route study](archive_probes/ROUTE_RESULTS.md) ([tables](archive_probes/ROUTE_TABLES.md))
  - [Expanded companion draft](../output/pdf/feedback_and_value_reuse_expanded.pdf) · [Reuse study](archive_probes/REUSE_RESULTS.md) ([tables](archive_probes/REUSE_TABLES.md)) · optional local package command: `python3 -m paper.archive_probes.reviewer_package`
  - [Fixed token controls](archive_probes/CODEBOOK_RESULTS.md) · [Prediction changes & curvature](archive_probes/CHOICE_RESULTS.md) ([tables](archive_probes/CHOICE_TABLES.md)) · [Controlling reliance](archive_probes/STEER_RESULTS.md) ([tables](archive_probes/STEER_TABLES.md))
  - **Frozen model repair, age & replay:** [Repair](archive_probes/REPAIR_RESULTS.md) ([tables](archive_probes/REPAIR_TABLES.md), [control](archive_probes/REPAIR_PRACTICE.md)) · [Training longer](archive_probes/REPAIR_AGE_RESULTS.md) ([tables](archive_probes/REPAIR_AGE_TABLES.md)) · [Replay selection](archive_probes/REPLAY_RESULTS.md) ([tables](archive_probes/REPLAY_TABLES.md))

---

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
