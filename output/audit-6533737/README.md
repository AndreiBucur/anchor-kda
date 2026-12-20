# AnchorKDA research audit

**20 December 2026 · Commit 6533737 · Major revision before submission**

The best result survives. At 68M parameters and 200M training tokens, adding a signed connection to the first recurrent layer's values reduced the equal-weight Python and English prediction loss by **1.53% across three matched seeds**. Blocking the direct gradient through that connection removed the benefit. The result held after checking the actual sampled training streams. This is the strongest lead for a paper and an interview.

I would hold the current preprint. The complete-document overlap claim fails, the proposed explanation is too strong, and the serving benchmark cannot establish the advertised GPU memory saving. Two reproducible numerical bugs also affect the released inference code. I preserved the original paper, code, figures, results and weights. These files document review findings and independent diagnostics. No paid compute or new model training was used for the research checks.

## Start here

| Question | Finding and detailed evidence |
|---|---|
| Can the loss reduction be trusted? | **Yes, within the tested regime.** [Training and gradient controls](mechanism.md) and [independent aggregate checks](aggregate.json) |
| Was evaluation free of train matches? | **Only for the final 512 targets in the single-document panel, under the stated 129-token test and reference archive.** [Overlap, comparator and retrieval audit](evaluation.md) and [exact scan](report.json) |
| Do the equations work in the released models? | The recurrences and absorption algebra check out. FP16 normalization and the GDN fallback fail stress inputs. [Math, numerical and memory review](decode.md) and [reproduced failures](numerics.txt) |
| Could a reviewer reproduce the paper? | Partly. A public checkout checks summaries. Full reconstruction needs local data. [Test, checkpoint, benchmark and release review](release.md) and [line coverage](coverage.txt) |
| What should the paper lead with? | [Suggested one-page research brief](brief.md) |
| How can another reviewer check this? | [Reproduction commands and scope](reproduce.md) |

## Results after independent checks

**1. The loss reduction is robust to the exact-match screen.** I replayed 6,103 optimizer steps of input sampling per seed, covering 199,983,104 training targets per stream. The three reconstructed batch hashes matched the training logs. The scanner compares full token sequences at every offset, disallows matches across sampled sequence boundaries and uses no model outputs in selecting rows.

| 1K evaluation mask | Baseline bpb | Signed bpb | Relative reduction | Signed minus base, 95% block interval |
|---|---:|---:|---:|---:|
| Original 512 windows | 1.011565 | 0.996087 | 1.530% | [−0.01649, −0.01450] |
| Exclude archive matches in target | 1.050531 | 1.034179 | 1.557% | [−0.01757, −0.01513] |
| Exclude archive matches anywhere | 1.052465 | 1.036019 | 1.563% | [−0.01792, −0.01499] |
| Exclude sampled matches in target | 1.031427 | 1.015594 | 1.535% | [−0.01695, −0.01473] |
| Exclude sampled matches anywhere | 1.033478 | 1.017323 | 1.563% | [−0.01739, −0.01496] |

Lower bits per byte means the model better predicts the continuation. Compare the two models within a row. The eligible documents differ across rows. The paired bootstrap draws 32 blocks of eight windows per domain with replacement, using common draws across arms and seeds, and averages Python and English equally. The intervals condition on the three seeds. Three wins in three seeds alone give two-sided sign-test p = 0.25 under independent fair signs. Precision about these documents should not be read as precision about future training runs. [Per-seed results, all eight arms](filtered.json)

The exhaustive archive scan found 87 of 256 Python target windows and two English ones with a match. Restricting to what entered training, seeds 42, 137 and 2026 saw a match in **41, 45 and 42** Python targets respectively and one English target each. In the 39 single documents, neither domain had any target match. English prefix 14 had a match in the sampled streams for 42 and 137. Python prefix 2 matched the archive only. These observations concern contiguous 129-token sequences in the 200M data. They cannot exclude shorter matches, semantic overlap or matches in the larger 164M model's separate corpus. [Verified sampled rows](sampled.json)

**2. The token-level association is smaller than the pooled statistic.** I reran the signed, convex and static arms on CPU in FP32, using all three seeds and the 30 original mechanism windows that survived the full-window check. For each layer and window I compared the gate with the cosine of raw and first-layer values. The last column averages the correlations of individual heads with defined variance.

| Gate | Pool heads and tokens | Subtract each head's mean first | Mean within-head correlation |
|---|---:|---:|---:|
| Signed | −0.1552 | −0.0517 | −0.0368 |
| Convex | +0.0676 | +0.0455 | +0.0419 |
| Static | −0.2682 | Undefined | Undefined |

The centered signed results were −0.1010, −0.0302 and −0.0241. Even a token-constant gate produces a large pooled statistic. The sign contrast survives centering, with a much smaller signed effect. This is an exploratory association. The experiment did not intervene on cancellation or rank itself. The effective-rank correlation is −0.964 for six arm means, −0.932 for 18 checkpoints and −0.390 after subtracting arm means. [Head-level diagnostic](heads.json)

**3. The practical performance claims need boundaries.** All 42 reported within-session loss comparisons favor the augmented model across six training pairs. The 68M 1B runs cost about $2.50 versus $2.47 in recorded training time, with 9.77 versus 9.76 GiB peak GPU memory. At the observed 900M point, only one of two seeds beat both final baseline scores. A repeatable 10% cost saving remains unestablished. The 11.8× state advantage comes from the hybrid backbone versus full attention. The augmentation adds no persistent state and the full hybrid cache still grows linearly.

The saved 164M batch-16 timing supports 2,830 versus 550 tokens/s on a synthetic 16K cache. The optimized baseline reaches 2,839. Eager retained a redundant cache of about 789 MiB. The reported 25.5% peak reduction needs a corrected benchmark. The trained FP16 M1 run also produced all-zero predictions and CPU GDN diverged on repeated tokens. Neither observation establishes an error in the original CUDA BF16 training.

## Revision order against the strategy

1. **Correct evidence before promotion.** Replace the affected overlap counts and masks, state the tested archive, document supplemental English selection and qualify 164M code. Its filtered document interval crosses zero. Fix reversed intervals at TeX line 553, the step-zero statement at 478, the monotonicity claim at 340, and the rank and gate interpretation at 574–603. Apply the corrections to the abstract, conclusion, both READMEs, explainer, evidence review and Figures 4–6 where applicable. Keep historical results labeled.
2. **Make the public demonstration reliable.** Fix normalization and GDN stability, add independent tests, align the public configuration with the proposed inference rule and correct cache lifetimes. Rerun timing only after same-device precision checks pass. Preserve historical logs and compare both models under the same optimization.
3. **Make the evidence inspectable.** Publish ordered loss and prediction vectors with provenance, generate table cells by run and metric, and provide one offline verification command. The source-built package and six reproducible figures are strengths. The current 682 spot checks miss deliberately corrupted headline numbers.
4. **Use the next research budget on one decision.** Determine whether signed-only training beats the local KDA baseline at a fixed quality target and fixed inference rule on genuinely held-out code. Declare the cost threshold, document groups and endpoint before looking. Include a task with headroom, such as selecting a correct patch using a dependency in another file. Measure solved tasks, time, GPU memory and failures. Reuse existing weights before considering paid runs. Current NIAH results do not meet the strategy's 30–75% difficulty target. No evidence here establishes a 500M scaling result, a general frontier-model win or upstream adoption.

The strongest hiring material is the matched gradient experiment plus a numerically verified decoder contribution. A smaller, accurate claim will be easier to defend in a technical interview. The audit cannot predict a hiring outcome.
