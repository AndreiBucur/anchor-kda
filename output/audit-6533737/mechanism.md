# Audit of the 200M study and mechanism claims

Reviewed commit `6533737`. Paths and lines refer to the unmodified source. No training or paid compute. I recalculated the archived metrics and inspected training, evaluation, checkpoint handling, figures and tests. I did not repeat GPU training or reconstruct activations from all checkpoints.

## Main result

The signed gate improved the prespecified equal-domain average in all three pairs. Its 1.53% relative loss reduction is credible for this model and training budget. It means better prediction of the next tokens at the same token count. These data do not establish lower cost to a target score, more debugging tasks solved, or a mechanism in which increasing rank itself causes the gain.

| Arm | Average 1K bits per byte | Share of signed gain |
|---|---:|---:|
| Base | 1.011565 | 0% |
| Detached | 1.012806 | −8.0% |
| Static | 1.002003 | 61.8% |
| Convex | 1.000947 | 68.6% |
| Nonnegative tanh | 1.000046 | 74.4% |
| Signed | 0.996087 | 100% |

- Rebuilt all nine top-level fields of `paper/continuation_results.json` from local logs and holdouts via `paper.continuation_results.audit`. All matched, including the 16 switches and confidence intervals. Rebuilt all five fields of `paper/option_b_results.json` with output redirected to a temporary directory. They matched, including the 40M controls, 200M contrasts, metadata and paired bootstrap intervals. Independently hashed decompressed weights against `paper/v0_mechanism_200m.json` for the five original arms. All 15 matched. The Option B builder also rehashed both 40M ReLU checkpoints. These are local files excluded from Git.
- Confirmed the signed minus baseline 1K deltas of −0.015275, −0.014508 and −0.016650. `rung2_gpu/pilot_eval.py:43–66` aligns the last 512 logits and labels, divides by exact decoded target bytes per window, then `paper/option_b_results.py:49–73` gives each window and domain equal weight. This differs from dividing total bits by total corpus bytes. Gate statistics use the packed spans. The paired resampling at `paper/option_b_results.py:76–105` estimates window uncertainty conditional on fixed runs. Three seeds do not support precise estimates of retraining uncertainty.
- `rung2_gpu/run_tier_b.py:38–65,96–122,138–153` copies shared tensors, checks values, replays the stream on resume and uses the same schedule. `rung15/nexus7_kda.py:509–511` detaches the reused tensor only. `rung2_gpu/continuation.py:21–57,119–149` rescales the activation gradient per microbatch. The direction-minus-strength contrasts were −0.002978, −0.003330, −0.002183 and −0.001310. All four paired intervals exclude zero. No branch log reported clipping. Three of four direction-versus-full intervals include zero. This supports a short-horizon direction effect at the activation, without identifying how Muon transforms a full parameter update or establishing the best rule over a complete training run.
- Recomputed the 16K paired bootstrap using the per-document arrays in `paper/clean_single_doc_200m_base_signed.json` and averaging the three seeds per document first. Signed minus base under fixed scaling is −0.035627 [−0.048870, −0.023053] on Python (17/19) and −0.015931 [−0.028883, −0.001692] on English (15/20). Verified all 12 decreases from native to fixed scaling on Log-N-trained models using recorded means. Signed beats convex on two of three seeds per domain at 16K. The seed 2026 convex model wins both domains.
- The Phase 2 files sit outside the Git checkout. The external archive supported an exact rebuild of the three Phase 2 summaries and verification of seven of the nine weight files. See [release checks](release.md) for missing files.

## Corrections before submission

### 1. The pooled correlation cannot identify a token-level mechanism

`paper/v0_mechanism_200m.py:175–226,249–256` flattens head and token axes together in each layer and window. A head can have a fixed gate and a systematically different alignment from another head. Pooling can therefore produce an association with zero token adaptation. This already happens in the paper. The static arm broadcasts one constant per head (`rung15/nexus7_kda.py:230–232`) yet gives **−0.2677**, stronger than signed **−0.1553**. The baseline's correlation is undefined and the code substitutes zero. The numerator uses population covariance and the denominator uses sample standard deviations, also attenuating each nonzero coefficient by (N−1)/N.

`paper/anchor_kda.tex:44,57,574,588–591,603,673` should describe a pooled head-token association. Remove the inference that this statistic demonstrates token-adaptive cancellation or explains the loss change. Line 603's range −0.296 to −0.155 covers arm means. Individual seed values span **−0.339651 to −0.101706**. The detached arm has stronger negative correlation and a more negative cross term than signed despite worse loss. For a token-level check, center each variable within each head and window, report within-head correlations only where defined, show the between-head component separately and report uncertainty by document and seed. A token-constant gate should have no estimable within-head correlation. An intervention is needed to show that cancellation causes the gain.

`paper/anchor_kda.tex:569,574,589` defines the cross term using u = g v₀. The convex computation at `paper/v0_mechanism_200m.py:196–208` correctly uses u = g(v₀ − v_raw). State the distinction. Convex C contains a shrinkage term and has a different interpretation. The identity R = 1 + C + ||u||²/||v_raw||² holds with the appropriate u. Signed C = −0.152 and R = 1.395 support opposing a component while increasing total energy.

### 2. Figure 6 fits six averages, and the rank definition needs a qualifier

`paper/make_figures.py:694–725` plots 18 points and fits **six arm means**. Correlation is −0.963798 for those means, −0.932170 across 18 individual checkpoints and −0.389894 after subtracting each arm's mean. These are descriptive statistics. The runs share training inputs and matched weights within seeds. Revise `paper/anchor_kda.tex:44,57,578,599,603,673` and public summaries to specify the aggregation. Replace the mechanism-law claim with an association. The intervention on direct feedback does not isolate effective rank as a mediator.

`paper/v0_mechanism_200m.py:74–93` and TeX line 574 agree on squared singular values. [Roy and Vetterli, Eq. 1](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf) normalize singular values. Keep the numbers and label the metric **Roy–Vetterli effective rank of the centered feature covariance**, whose eigenvalues are proportional to squared singular values of the centered activation matrix. The mean pairwise cosine at lines 96–109 uses an evenly spaced 256-token subset of each 1,024-token sequence. Document this subsampling.

Reproduce the correlation diagnostic from the repository root with Python and NumPy.

```python
import json
from pathlib import Path
import numpy as np

def load(stem):
    return json.loads(Path("paper", stem + ".json").read_text())

arms = load("option_b_results")["main_200m_3seed"]
geometry = load("v0_mechanism_200m")["arms"]
convex = load("convex_200m")["seeds"]
seeds = ("42", "137", "2026")
x = [[geometry[a]["seeds"][s]["v0_eff_rank"] for s in seeds] for a in arms]
y = [[arms[a]["seeds"][s]["mean"] for s in seeds] for a in arms]
x.append([convex[s]["v0_mechanism"]["v0_eff_rank"] for s in seeds])
y.append([convex[s]["hold200"]["full_mean"] for s in seeds])
x, y = np.array(x), np.array(y)
for transform in (lambda z: z.mean(1), lambda z: z.ravel(),
                  lambda z: (z - z.mean(1, keepdims=True)).ravel()):
    print(np.corrcoef(transform(x), transform(y))[0, 1])
```

### 3. Correct the direction and interpretation of the factorial contrasts

`paper/anchor_kda.tex:553` reports negative deltas with intervals for their opposites. `paper/factorial_2x2_200m.py:287–299` computes signed fixed minus signed+Log-N fixed. For the reverse comparison, **signed+Log-N fixed minus signed fixed**, reverse the sign and swap the bounds.

| Domain | Difference in bpb | 95% document interval |
|---|---:|---:|
| Python | −0.003431 | [−0.011412, +0.003923] |
| English | −0.007283 | [−0.015184, −0.000689] |

This compares two training recipes under fixed inference. It is not the change from replacing learned slopes on the same weights. That change on the combined arm is approximately −0.00547 Python and −0.00596 English across the three seeds. The English comparison above favors combined training conditional on these seeds. Report that alongside the simpler recipe. The separate comparison against native combined has intervals spanning zero on both domains. It supports similar observed means, without proving equivalence. There is no declared equivalence margin. The proposed combination of signed-only training with SWLA retrieval also needs a direct retrieval test on those weights.

The full 1K reduction ratios are 94.3498% for signed alone and 7.9194% for Log-N alone. The +0.000372 interaction reduces their sum by 2.269 percentage points. Adding Log-N **after signed** delivers 0.000927 bpb, or 5.65% of the total gain. All three `signed_logn_minus_signed` intervals include zero. Under the original sampled mask, the target-clean ratios are 94.1436% and 8.4270%, with interaction +0.000446. Replace “exact same split” with “similar split”. Lines 490 and 545 should use the same baseline rounding. The raw mean is 1.011564864, which rounds directly to 1.01156. The second table double-rounds to 1.01157.

### 4. Distinguish shared weights from identical step-zero behavior

`paper/anchor_kda.tex:475–478` says all six arms share step-zero loss. The convex gate has zero weights and bias logit(0.05), hence the initial value is 0.95 v_raw + 0.05 v₀ (`rung15/nexus7_kda.py:210–218,230–240,280–285`). No identity guarantee applies. On CPU with `matched_model(arm, 42, PRESETS["dryrun"], True)`, tokens 0 through 31 and targets 1 through 32, all hashes began with `b87c1438d39a`. The base, signed, static, half-tanh and detached models yielded identical logits and CE 8.40926552. Convex yielded CE 8.40898418 and a maximum logit difference 0.0598546. The Log-N arms also changed initial logits as expected. This correctness check is a counterexample to the identity assumption, not a reconstruction of the unarchived convex first batch. Retain the shared-tensor and sampled-batch claims where verified. Publish actual step-zero losses if claiming equality on a particular batch.

The interpolation algebra matches [RWKV-7, Eqs. 8–10 and reference implementation](https://arxiv.org/pdf/2503.14456). The reference uses a token-shifted value input and a low-rank gate. Here a per-head affine projection is broadcast across value channels. Call this an RWKV-7-style convex control. It changes raw-value shrinkage, gate activation, initial value and derivative together. The half-tanh comparison better isolates the gate family, but also disables negative-side derivatives. The 40M ReLU result weakens a saturation-only explanation, without ruling it out at 200M. Document the chosen unit derivative at zero for ReLU too. Distinguish the three RTX 4090 sessions from subsequent Phase 2 runs and supply environment records for C01–C03. The L4 Log-N arms at line 533 were run separately, so a hardware/software difference coincides with the learned-scaling factor. Matching input hashes cannot exclude numerical effects relevant to the small Log-N delta.

## Verification and test gaps

- `tests/test_continuation.py:10–43,60–87` has useful algebraic and source-preservation checks. Extend to direct comparison against independently obtained ordinary and total gradients in a real block and mixed precision. The hook at `rung2_gpu/continuation.py:27–41` reconstructs ordinary by subtracting a captured gradient from the accumulated total, so small residuals can be lost before FP32 conversion. Qualify “fixed norm” as the microbatch activation constraint.
- `tests/test_swla_and_v0_mech.py:57–84` checks loose ranges. Despite the test name it never asserts the cross-term identity. A centered identity matrix has rank 7 here, and a centered constant matrix is zero. Add a nonuniform known spectrum, a true centered rank-one example and a head-dependent constant-gate counterexample. Compare the manual trace against the real model forward on the same inputs.
- `tests/test_phase2_components.py:71–82` checks the shared hash before perturbing gates. Add the expected 0.05 mixing and absence of initial output identity. Lines 305–329 test several expected directions in committed summaries. The comment at 315 lists four ranks while the test checks only the endpoints. Add failure cases that swap document order, reverse an interval, drop a seed, or change a summary without changing raw values.
- `paper/convex_200m.py:61–79,102–106,183–198` and `paper/factorial_2x2_200m.py:87–115,329–355` copy reference signatures, then verify the copied reference against the same source. The raw builders have additional checks, but the committed-only paths cannot establish independent provenance. The factorial builder compares only combined-arm pool hashes across seeds and omits the other arms in that check. Both builders should check holdout hashes, document identity and order, expected tag and seed, and post-evaluation weight hashes for every arm before pairing. `rung2_gpu/phase2_colab.py:149–170,313–318` reuses completed artifacts by existence without validating every input. An old dry-run result or changed pool can silently skip computation.
- Export per-window or per-document scores, ordered IDs and observed provenance for each arm alongside checksums. Recompute the means, deltas, switch comparisons and intervals in public CI from those vectors. `paper/option_b_results.py:109–116,272–274` writes to the canonical results while auditing. Add a read-only comparison mode. The local raw rebuild demonstrates a strong internal record. A clean clone cannot yet repeat that check.
