# Audits, Post-Fix Replays & Archived Companion Drafts (`output/`)

> **Current status (21 December 2026):** The pre-revision issues flagged in [`audit-6533737/`](audit-6533737/README.md) (commit `6533737`, including the *"I would hold the current preprint"* recommendation) were addressed in [`revision-b028f95/`](revision-b028f95/README.md) and the revised 12-page paper ([`paper/anchor_kda.pdf`](../paper/anchor_kda.pdf)). For the current audited findings and open limits, start with [`README.md`](../README.md), [`paper/KDA_EVIDENCE.md`](../paper/KDA_EVIDENCE.md), and [`paper/README.md`](../paper/README.md).

## Contents

| Path | Status | Contents |
|---|---|---|
| [`audit-6533737/`](audit-6533737/README.md) | Frozen pre-revision audit | Independent 20 Dec 2026 review of commit `6533737` (exact stride-1 overlap scan, per-seed batch replay, head-centered gate analysis, and pre-fix numerical reproductions). Preserved verbatim under [`audit-6533737/SHA256SUMS`](audit-6533737/SHA256SUMS). |
| [`revision-b028f95/`](revision-b028f95/README.md) | Post-fix verification | CPU and Apple M1 MPS correctness replays after fixing FP16 RMSNorm accumulation and the CPU scalar GDN fallback, plus the validation-only 16K pool manifest. |
| [`pdf/`](pdf/) | Archived companion drafts | Companion 13 Dec 2026 small-model value-reuse drafts ([short](pdf/feedback_and_value_reuse.pdf), [expanded](pdf/feedback_and_value_reuse_expanded.pdf)); see [`paper/archive_probes/README.md`](../paper/archive_probes/README.md). |

## Integrity & Local Release Bundles

Check the frozen pre-revision audit digests from the repository root:

```bash
(cd output/audit-6533737 && shasum -a 256 -c SHA256SUMS)
```

Self-contained reviewer ZIP bundles (`output/anchor_kda_review.zip` and `output/feedback_review.zip`) are gitignored and can be built locally with `python3 paper/package_review.py` and `python3 -m paper.archive_probes.reviewer_package`.
