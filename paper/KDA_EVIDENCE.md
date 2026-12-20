# What AnchorKDA already demonstrates

20 December 2026 · [Main study](README.md) · [Research timeline](../lab/TIMELINE.md) · [Recompute the comparisons](kda_evidence.py)

**The strongest result is better next-token prediction at similar training throughput and memory use.** The reference is our local Kimi-style KDA hybrid. All comparisons below use existing results. No new training or cloud charges.

## Prediction quality

The full AnchorKDA recipe had lower loss on all seven reported evaluations for each pair. The evaluations cover Python at 1K, 4K, 8K and 16K and English at 1K, 4K and 8K. These are five training pairs with repeated measurements on related data. Counting them as 35 independent replications would overstate the evidence.

| Training pair | Tokens per model | Lower loss | 16K code loss reduction | Training speed change |
|---|---:|---:|---:|---:|
| 20M Muon | 300M | 7/7 | 16.4% | +0.6% |
| 68M Muon, seed 42 | 1B | 7/7 | 13.4% | −0.5% |
| 68M Muon, seed 137 | 1B | 7/7 | 10.5% | −1.2% |
| 164M Muon | 1.5B | 7/7 | 7.4% | −0.3% |
| 68M AdamW | 80M | 7/7 | 7.6% | +8.3% |

[Stage 3](../rung2_gpu/stage3_chinchilla_results.json) and [Stage 4](../rung2_gpu/stage4_scaling_results.json) used RTX 4090s. Each loss measurement covers at least 262,144 tokens. Training budgets differ by scale. The table cannot identify a scaling law. The older runs matched token counts and seeds within a pair but did not guarantee identical initialization of all shared weights.

At 68M and 1B tokens, averaging the two seeds first, code loss fell **1.3% at 1K and 12.0% at 16K**. English loss fell 1.0% at 1K and 2.3% at 8K. These are relative reductions in prediction loss, not percentages of coding tasks solved. On the [full 5,153-item LAMBADA test](tier_a_results.json) the available 68M pair gained 149 correct final words and the 164M pair gained 155. HellaSwag results were mixed. Exact 16K copying remained weak at 0% and 3.3% for the two 68M AnchorKDA runs.

## What drove the gain?

At 68M and 200M tokens, the [three-seed comparison](option_b_results.json) holds shared starting weights and input streams fixed. Mean Python and English loss fell from 1.01156 to 0.99609 bpb. The same signed gate with its direct gradient blocked scored 1.01281. A [convex alternative](convex_200m.json) reached 1.00095 but changed initialization and shrinkage as well as gate sign. The [short branches](continuation_results.json) favor restoring gradient direction over matching only its magnitude. The experiment leaves the role of representation geometry open.

The signed-only improvement is 1.53% on all windows, 1.56% after excluding archive matches anywhere and 1.54% after excluding each seed’s sampled target matches. [Results by mask](../output/audit-6533737/filtered.json) use equal domain weights. The 95% block interval for the original difference is −0.01649 to −0.01450 bpb conditional on these seeds. All three seeds favor the signed gate. With only three independent pairs, the two-sided sign test gives p = 0.25.

## What survives at 16K?

[Common fixed scaling](factorial_2x2_200m.json) narrows the gap. After removing two matching prefixes, signed-only minus baseline averages −0.03434 bpb on 18 Python and −0.01545 on 19 English documents. Among the older complete-recipe pairs, the filtered 164M Python interval spans zero. Thirteen supplemental English documents used a different split rule. The available reference archive covers 1.01B tokens, while 164M used 1.515B. See [the overlap review](../output/audit-6533737/evaluation.md).

## Practical cost

At 68M and 1B tokens the mean training rate moved from 99,914 to 99,033 tokens/s, peak GPU memory from 9.76 to 9.77 GiB, and estimated training-only cost from $2.47 to $2.50 at the recorded rate. Both models used 48.64 MiB of estimated state at 16K. The hybrid already provided the memory benefit. In a short 16-step single-request RTX 4090 test at 16K, uncompiled eager generation fell from 170.15 to 152.75 tokens/s.

A retrospective check of the [sampled 1K training curves](../rung2_gpu/run_stage3_chinchilla.py) compares the actual AnchorKDA measurement near 900M tokens with KDA near 1B. For seed 42 the earlier AnchorKDA point beat both final KDA scores at 9.5% lower training cost. For seed 137 it beat English but missed code by 0.0021 bpb at 8.9% lower cost. These 16-batch measurements do not support a reliable 10% cost saving across seeds. Training time excludes evaluation and setup.

The [historical decode benchmark](decode_bench_cuda.json) used a repeated 1K cache. At 164M and batch 16 the optimized baseline slightly exceeded optimized AnchorKDA, 2,839 versus 2,830 tokens/s. Eager retained a redundant cache of about 789 MiB. The old peak reduction cannot be attributed to the optimization. The [revised benchmark](decode_bench.py) needs a fresh GPU run before making memory claims.

## Decision against the research strategy

Keep signed reuse as the candidate and unmodified KDA as the control. Use the same inference scaling and hardware for both. Choose a quality threshold before training and count time, memory, failures and dollars to reach it. Test whether the gain transfers to a task with headroom, such as selecting a patch that depends on another file. These are open questions. None of the current measurements demonstrates lower cost per solved software task.
