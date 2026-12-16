# What to learn before Tier B

Keep the three paired seeds for the main baseline versus signed-gate comparison. Before committing to the full runs, make their first 40M tokens resumable and run two seeds with two extra controls. **The highest-value new control is to block gradients only through the reused first-layer value.** That tests a possible optimization benefit while preserving the forward computation. Keep the final evaluation separate from these exploratory checks. No Tier B training was launched for this analysis.

## What the existing models tell us

The historical AnchorKDA and Kimi-KDA models differ in more than the first-layer value path. They bundle changes in the write rate, attention scaling and value reuse, and their shared initialization was not matched as in Tier B. We have one checkpoint pair per scale, with different seeds and training budgets across scales. Intervals below are exploratory 95% paired percentile bootstraps conditional on the checkpoints. They do not measure training-seed uncertainty. All changes in loss are in bits per byte (bpb) unless specified.

### 1. Most extra correct completions involve a word already in the passage

We split all 5,153 LAMBADA items by case-insensitive whole-word occurrence of the final answer in the preceding text. Entries are net additional exact answers and percentage-point gains for AnchorKDA over Kimi-KDA. The last column directly compares the two gains, resampling items within each group.

| Checkpoint pair | Mentioned earlier (4,235) | Absent (918) | Difference in gains, pp |
|---|---:|---:|---:|
| 68M, seed 137 | +145, +3.42 pp | +4, +0.44 pp | +2.99 [1.60, 4.38] |
| 164M, seed 42 | +151, +3.57 pp | +4, +0.44 pp | +3.13 [1.81, 4.45] |

Both models rarely solved the absent cases. Repetition correlates with difficulty and answer type. For 179 answer words appearing under both conditions (547 items), we compared the change in answer negative log likelihood within each word and then weighted words equally. The extra reduction for mentioned answers was 0.686 nats [0.433, 0.937] at 68M and 0.420 [0.190, 0.652] at 164M. The corresponding accuracy contrasts were inconclusive. The natural split alone cannot establish copying or reasoning.

**Can the model choose between equally frequent words?** We sampled 128 of 684 eligible prompts before scoring. Each had two title-case single-token candidates appearing once each. We exchanged their positions, preserving the token counts. For original answer A and distractor B, define sensitivity as half the change in the A-minus-B logit margin from original to swapped. The paired AnchorKDA gain was +0.231 [0.031, 0.435] at 68M and −0.008 [−0.220, 0.196] at 164M. The gain in preferring A originally and B after swapping was +5.47 pp [−2.34, 13.28] and +3.13 pp [−3.13, 9.38]. The 164M margin estimate changed sign by which word appeared later, with both order-specific intervals crossing zero. See [raw margins and order splits](preflight_swap.json).

Word swaps can change plausibility and logit scale can change margins. Treat this as a sensitivity probe. For a cleaner follow-up, use fresh paired passages with two interchangeable names or identifiers. Give each exactly one occurrence, balance which occurs last, hold the query fixed, and swap the bindings. Require the preferred answer to switch correctly in both directions. Include an independent check that the models can solve the short version before interpreting longer distances.

### 2. A smaller penalty for extra context can look like better retrieval

In the ten archived packed 16K inputs per domain, just three code inputs and one English input contained no document boundary. In four English inputs, **none** of the final 512 targets could see more text from its own document at 16K than at 1K. Even there the 68M model's loss rose less than Kimi's (+0.0267 vs +0.0444), as did the 164M model's (+0.0221 vs +0.0324). Across all ten code inputs both models worsened on average at both scales. All comparisons use the same fixed Log-N rule. These are tiny descriptive groups.

**Direct 4K intervention.** We reassembled the 20 contiguous Tier A spans per domain and selected every complete document containing at least 4,097 tokens. We scored the same final 512 targets from each document's first 4,097 tokens using three inputs. The short input uses the last 1,024 input tokens. Both long inputs prepend 3,072 tokens, taken from the same document or a randomly paired document in the same domain. Each pair exchanges prefixes in both directions. The 68M seed-137 models use common fixed Log-N. The [raw scores](preflight_prefix.json) include document offsets and reciprocal-pair bootstrap estimates.

| Domain | Model | Real minus short | Unrelated minus short | Unrelated minus real |
|---|---|---:|---:|---:|
| English | Kimi | −0.0070 | +0.0513 | +0.0582 |
| English | Anchor | −0.0458 | +0.0049 | +0.0507 |
| Code | Kimi | −0.0365 | +0.0493 | +0.0859 |
| Code | Anchor | −0.0687 | +0.0194 | +0.0881 |

The last column keeps length and scored positions fixed. It measures the benefit of replacing an unrelated prefix with the real prefix. The middle column also includes the cost of changing length and the position-dependent scaling. A splice can create an artificial discontinuity. Neither contrast isolates exact retrieval. Use multiple donors per target in the larger experiment, assign them before scoring, and cluster uncertainty by independent document groups.

On eight English documents Anchor gained 0.0388 bpb more from real context than Kimi did, relative to each model's short input. The penalty for unrelated history was 0.0464 bpb smaller. Replacing unrelated with real history actually benefited Kimi by 0.0075 bpb more. Thus the apparent English advantage is consistent with reduced interference. Four independent donor pairs are too few for a strong statistical claim.

On 18 code documents Anchor gained 0.0321 bpb more from real context, with 0.0299 bpb less penalty for unrelated history. The benefit of replacing unrelated with real history differed by only +0.0023 bpb [−0.0082, +0.0125] in Anchor's favor. This pattern motivates a direct test of interference at 16K. It remains possible that changes in position scaling or how the model handles the splice explain part of it. Add a short input with the long window's position indices for the scaling rule, and compare the two short scores.

### 3. Token-dependent strength and sign both deserve a control

We recorded each native gate on 10 code and 10 English suffixes of length 1,024, scoring the last 512 targets. We replayed the same causal traces while substituting either the sign of the head's calibration mean or its calibration RMS magnitude. Calibration used 2,048 tokens from each of eight other spans. Replaying untouched gates reproduced logits on each domain's first example. Native and fully fixed losses matched the earlier CUDA scores within 0.0001 bpb per span.

| Frozen model | Domain | Cost of fixed sign | Cost of fixed magnitude | Sign cost minus magnitude cost, 95% interval |
|---|---|---:|---:|---:|
| AnchorKDA 68M | Code | +0.00338 | +0.01799 | −0.01460 [−0.02114, −0.00864] |
| AnchorKDA 68M | English | +0.01002 | +0.01757 | −0.00755 [−0.01220, −0.00293] |
| AnchorKDA 164M | Code | +0.00528 | +0.00311 | +0.00216 [−0.00130, 0.00531] |
| AnchorKDA 164M | English | +0.01735 | +0.00293 | +0.01442 [0.00958, 0.01981] |
| AnchorGDN 68M | Code | +0.02075 | +0.04520 | −0.02445 [−0.03668, −0.01285] |
| AnchorGDN 68M | English | +0.00603 | +0.03795 | −0.03193 [−0.04013, −0.02336] |

The interventions change different amounts of the signal. Their costs show reliance in the trained network. The reversal on English motivates testing sign separately, but size, training exposure and seed are confounded. A model trained with a constraint may compensate.

### 4. Value reuse also opens a substantial gradient path

The same first-layer value tensor enters the ordinary recurrent block and feeds later gates. At fixed weights we split these two uses into independent copies with identical numerical values. Automatic differentiation gives two partial gradients of the same loss. Their sum recovers the gradient of the shared tensor by the chain rule. On the first span of each model and domain we checked exact logit equality and numerical agreement of the summed gradient with the native one.

Each cell summarizes ten spans of 128 next-token losses. Ratios and cosine similarities are medians over spans.

| AnchorKDA | Domain | Direct gradient norm / ordinary norm | Cosine between paths | Direct norm larger |
|---|---|---:|---:|---:|
| 68M | Code | 1.32 | 0.052 | 10/10 |
| 68M | English | 1.04 | 0.073 | 6/10 |
| 164M | Code | 1.63 | 0.057 | 10/10 |
| 164M | English | 1.28 | 0.076 | 8/10 |

Both scales use the same ten code spans. The extra path carries a gradient of comparable or larger size and a different direction in the space of first-layer value activations. These measurements leave the benefit to parameter updates and learning speed open. In a miniature model the path contributed zero when the gates were initialized to zero and a nonzero gradient after opening them. Repeat the measurement during training to learn when the effect emerges.

## Proposed pilot and decisions

1. **Before renting**, add a real step limit and restart support to the [runner](../rung2_gpu/run_tier_b.py). Its current 40M files contain evaluation weights only. Selecting B01 and B02 starts two full runs. Test an interrupted restart against an uninterrupted miniature training run, including Muon and AdamW buffers, RNG and sampler state, learning rate, batch digest and parameter agreement. Record validation loss, examples per second, gradient clipping frequency and gate statistics through warmup and at 20M and 40M. Recheck speed and memory on the actual GPU.
2. **Train four variants at 68M** with seeds 42 and 137. Use the same initial shared tensors, batches, 400-step warmup and 1B-token schedule. Pause at step 1,220. Compare baseline KDA, signed dynamic, static signed, and signed dynamic with only the reused first-layer value detached. The fourth arm has identical forward predictions at equal weights. It removes the direct gradient through the reused value while retaining the usual layer path and gate gradients. Test equality before any updates and verify that gradients diverge once gates open.
3. **Choose the next experiment on development data.** Compare per-seed losses on identical 1K targets and 4K prefix controls, separately for code and English. Check whether each model beats its own short-context loss. Pause for nonfinite losses, broken matching, or failed restart parity. If the signed advantage is consistent across both seeds and through the last two measurements, continue the planned matched comparison. If it is small, delayed or mixed, extend the relevant pairs to 200M on the same schedule before deciding. Never drop an unfavorable seed. Use fresh data and the full prespecified seed set for the final estimate, and disclose any pilot-based selection.
4. **Let the controls determine the claim.** If the detached arm keeps the gain, direct gradient flow through the reused value may be dispensable. If it loses the gain, investigate optimization as a contributor. If static is competitive, retain it at 200M and measure its speed. If dynamic wins, test a head that learns one polarity and varies strength by token, e.g. `tanh(a_h * 2 * sigmoid(W_h x))`. With both parameters zero it starts at zero like signed gating, though the strength projection receives no gradient until the head scalar moves. The planned positive-only arm begins at 0.05 and also changes the activation function. Neither control alone isolates the sign perfectly.

The eight prefixes total 319,815,680 training tokens. At the historical 99k tokens/s and $0.89/hour, this is about $0.80 in training time. Reserve roughly $1–$2 within the proposed $25–$30 envelope, subject to measured throughput, data preparation, evaluation and transfer. Resuming the six planned prefixes leaves only two extra 40M prefixes for the detached arm.

## Protect the final evaluation

- The [evaluator](../rung2_gpu/eval_tier_b.py) reserves 128 × 16,385 = 2,097,280 packed tokens per domain. The nominal 3M cache then has space for at most 55 more complete spans even before document filtering. The final document may overshoot the token target. Build a separate pool by counting eligible long documents and record actual counts before training. Use one span per document, disjoint repository or document IDs across splits, stable identifiers and hashed manifests. Exclude these exploratory examples. Avoid the training data builder’s process-dependent Python hash fallback for missing metadata.
- Report native 1K, common fixed scaling at 16K, and the original full LAMBADA score as planned. Mark the existing LAMBADA test split as previously examined. Keep repetition and swap analyses secondary. Use independent development items for model selection.
- Across the four historical packed 16K comparisons, the standard deviation of paired span differences ranged from 0.020 to 0.029 bpb. At 128 independent spans that suggests sensitivity around 0.005–0.007 bpb (rough normal approximation, two-sided 5%, 80% power, 2.8 × SD / √128). Ten pilot spans give an imprecise variance estimate. This calculation excludes seed variation, multiple comparisons and document clustering. Keep paired seeds even if it means running fewer secondary variants.

## Reproduction

Run from the repository root with the archived Tier A caches and verified checkpoints in place. Each module writes a same-named JSON file here. The slice analysis uses saved scores. The other four use frozen models. Results were collected locally with no cloud cost.

```bash
python3 -m paper.preflight_slices
python3 -m paper.preflight_swap
python3 -m paper.preflight_gates
python3 -m paper.preflight_gradient
python3 -m paper.preflight_prefix
python3 -m pytest -q tests/test_preflight.py
```
