# AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?

**Author:** Andrei Bucur (Independent Research) — `andrei.bucur.research@gmail.com` · ORCID: [0009-0007-3257-1579](https://orcid.org/0009-0007-3257-1579)

[Paper PDF](anchor_kda.pdf) · [LaTeX source](anchor_kda.tex) · [Evidence review](KDA_EVIDENCE.md) · [Research timeline](../lab/TIMELINE.md) · [Pre-revision review](../output/audit-6533737/README.md)

## Matched training at 68M parameters

At 200M training tokens, signed value reuse lowered loss from 1.01156 to 0.99609 bits per byte across three matched seeds. Blocking the direct gradient raised it to 1.01281. The signed improvement survives exact matching against both the available training archive and replayed training batches. The paired intervals condition on the three seeds.

| Question | Evidence | Interpretation |
|---|---|---|
| Does the direct gradient matter? | [Training arms](option_b_results.json), [short branches](continuation_results.json), [convex control](convex_200m.json) | The gate remains trainable when detached. Short branches favor restoring activation-gradient direction. The convex arm starts with 5% reuse. |
| Is the result sensitive to matching? | [Every-offset screen](overlap_audit_exact.json), [replayed batches](../output/audit-6533737/sampled.json), [paired loss estimates](../output/audit-6533737/filtered.json) | 87 Python and two English target windows matched the archive. The older [strided report](overlap_audit.json) undercounts matches. |
| What changes at longer contexts? | [Factorial](factorial_2x2_200m.json), [matched 16K scores](clean_single_doc_200m_base_signed.json), [sensitivity analysis](../output/audit-6533737/evaluation.md) | Compare native and fixed inference separately. The factorial’s legacy 1K column retains the old mask. Combined training has a small conditional English advantage under fixed inference. |
| Do the gates cancel redundant information? | [Original geometry](v0_mechanism_200m.json), [centered analysis](../output/audit-6533737/heads.json) | The signed correlation weakens from −0.1552 to −0.0517 after subtracting head means. The six-arm rank fit is descriptive. |
| What happens in longer runs? | [68M](../rung2_gpu/stage3_chinchilla_results.json), [20M and 164M](../rung2_gpu/stage4_scaling_results.json), [RoPE control](rope_tf_1b.json), [40M ablation](../rung2_gpu/stage2_ablation_results.json) | The historical recipe bundles signed gates, learned scaling and a wider write rate. Training cost to a target remains uncertain. |
| Does it retrieve exact answers? | [Tier A](tier_a_results.json), [external tasks](zeroshot_eval.json), [sliding windows](swla_niah.json) | LAMBADA gains 149 and 155 words. HellaSwag uses custom prompts. Exact retrieval remains unreliable. |
| How fast is decoding? | [Archived CUDA](decode_bench_cuda.json), [MPS](decode_bench.json), [diagnostics](../output/audit-6533737/decode.md), [revised benchmark](decode_bench.py) | The synthetic timing is shared across architectures. Historical peaks are confounded. Earlier MPS FP16 outputs included all-zero rows. |

## Reproduce the checks

Run these commands from the repository root in a fresh checkout.

```bash
python3 -m pip install -e ".[dev]"
bash scripts/verify_paper.sh
python3 -m pytest -q tests/
```

The script checks ordered rows and headings for all 14 tables, selected prose, paired comparisons, and archived study summaries. The checks can detect transcription errors. Regenerating the underlying scores requires the external weights, data and training logs. The RoPE throughput entry is historical and has no corresponding field in the released summary. The stricter command `bash scripts/verify_paper.sh --require-checkpoints` requires five local Tier A checkpoint files. The sixth long-run checkpoint, RoPE, resides in a separate archive. We located 24 of the 26 short-run weight files. B13 and B16 have only the archived results available for review.

```bash
python3 paper/make_figures.py
(cd paper && tectonic anchor_kda.tex)
```

## Rebuild or extend the evaluation

- The [audit instructions](../output/audit-6533737/reproduce.md) describe the independent checks and required external artifacts. With local arrays and a C compiler, `python3 -m paper.overlap_audit --rebuild` regenerates the exhaustive report. Verification alone does not rescan the training set. Fresh mechanism runs verify the input hashes against the exhaustive mask and write `v0_mechanism_200m_exact.json`. The historical table keeps its own inputs and report.
- The [original document results](clean_single_doc_68m_164m.json) include one matched prefix in each domain, zero target matches and 13 supplemental English rows of uncertain split membership. The 1.01B-token scan cannot certify the larger 164M training pool. [New pool construction](clean_long_eval.py) uses the training split rule, checks every start and records row provenance. New foreign-prefix controls preserve the 1K suffix and average up to three donors. Use `legacy_foreign_control=True` to replay the original intervention. Keep new outputs separate from historical ones.
- The [numerical replay](../output/revision-b028f95/README.md) checks two trained checkpoints after the fixes. New MPS timings synchronize each step to bound memory. The [benchmark](decode_bench.py) requires a fresh `--out` path. It tiles a 1K prefill, checks outputs at the timed precision and records setup and timed peaks separately. Its speed includes output checks. No replacement GPU timing or memory estimate is available.
- [Figure data and historical studies](archive_probes/) document earlier experiments. Their claims should be read alongside the dated corrections in the [timeline](../lab/TIMELINE.md).

## Follow-up experiments on training feedback

The [lab timeline](../lab/TIMELINE.md) collects positive and negative results. The [matched decay comparison](archive_probes/DECAY_RESULTS.md) tests whether a shared or channel-specific forgetting rate changes the effect of restoring feedback.

The [prior-work review](FEEDBACK_PRIOR_WORK.md) distinguishes established value reuse from the training question. The [200M KDA study](RESULTS_200M.md) isolates the direct gradient through the reused value. The [small-model screen](archive_probes/TRANSFER_RESULTS.md) tests transfer to two architectures. The [timing experiment](archive_probes/TIMING_RESULTS.md) tests early, late and adaptive feedback on six new seeds. These are separate follow-ups to the technical report.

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
  title         = {AnchorKDA: Does the Backward Path Matter When Hybrid Attention Reuses Early Values?},
  author        = {Andrei Bucur},
  year          = {2026},
  howpublished  = {Preprint, \url{https://github.com/AndreiBucur/anchor-kda}},
  note          = {ORCID: 0009-0007-3257-1579}
}
```
- **Code:** [Apache License 2.0](../LICENSE) · **Paper & Figures:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
