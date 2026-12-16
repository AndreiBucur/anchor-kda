# What AnchorKDA already demonstrates

15 December 2026 · [Main study](README.md) · [Research timeline](../lab/TIMELINE.md) · [Recompute the comparisons](kda_evidence.py)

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

- In the [3-seed matched 68M experiment at 200M tokens](option_b_results.json) (expanding [RESULTS_200M.md](RESULTS_200M.md) to seeds `42, 137, 2026`), adding the learned signed `tanh` gate reduced average 1K Python and English loss from `1.01156` to `0.99609` bpb (`-1.53%`, `3/3` seeds and `6/6` seed×domain pairs). A static signed gate reached `1.00200` (`61.8%` of gain), a non-negative `half_tanh` gate reached `1.00005` (`74.4%` of gain, trailing signed `tanh` on all 3 seeds by `0.00371–0.00432` bpb; unbounded ReLU similarly trailed signed `tanh` by `0.00667` bpb at 40M), and keeping the copy available while blocking its direct training feedback (`stopgrad`) gave `1.01281` (`3/3` worse than baseline). This is the strongest evidence for both the direct feedback path and the value of negative gate signs in KDA. The full 1B-token recipe changed multiple things.
- The [short ablation](../rung2_gpu/stage2_ablation_results.json) found that widening the write rate alone hurt 16K code loss. The [separate version without widening](../rung2_gpu/stage2_nohh_results.json) reached 0.74595 versus 0.74693 with widening. Different sessions and an initialization issue limit attribution. Keep the ordinary write range as a serious candidate.
- Giving both models the same fixed attention scaling rule on [identical 16K code targets](paired_controls.json) left a 0.03646 bpb advantage at 68M, with a paired 95% interval of 0.01968 to 0.05418. At 164M the advantage was 0.01365 and the interval ranged from −0.00198 to 0.03028. Each comparison used ten spans from one checkpoint pair. Position scaling accounts for part of the long-context result. The full 12% cannot be assigned to value reuse alone.

## Practical cost

At 68M and 1B tokens the mean training rate moved from 99,914 to 99,033 tokens/s, peak GPU memory from 9.76 to 9.77 GiB, and estimated training-only cost from $2.47 to $2.50 at the recorded rate. Both models used 48.64 MiB of estimated state at 16K. The hybrid already provided the memory benefit. In a short 16-step single-request RTX 4090 test at 16K, uncompiled eager generation fell from 170.15 to 152.75 tokens/s.

A follow-up inference-only decode benchmark on the saved 68M (`s137`) and 164M (`s42`) checkpoints ([decode_bench_cuda.json](decode_bench_cuda.json) on NVIDIA RTX 4090 `bf16` and [decode_bench.json](decode_bench.json) on Apple M1 MPS `fp16`, [`fast_decode.py`](../fast_decode.py)) tested two symmetric zero-retraining optimizations (FP32 max logit diff `≤ 2.77e-5`, 8/8 argmax agreement):
- **Symmetric projection fusion + host-side Log-N (`fused_0byte`, 0 extra state bytes):** Eliminated AnchorKDA's eager decode deficit on RTX 4090 (`164M B=1 16K`: `138.0 → 171.4 tok/s`, `+24.2%`; `68M B=1 16K`: `157.0 → 174.4 tok/s`, ahead of Kimi-KDA `166.8 tok/s`) and on Apple M1 MPS (`52.07 / 31.50 / 20.79 / 11.21` vs Kimi-KDA `52.49 / 30.94 / 20.57 / 10.98 tok/s`).
- **Exact scalar-factored QK-Norm MLA absorption (`fused_absorbed`, +3.0% state at 16K):** On NVIDIA RTX 4090 `bf16`, sustained flat batched (`B=16`) 16K throughput of **`2,830.4 tok/s`** at 164M (**`5.14×`** over eager `550.3 tok/s`, within `0.3%` of Kimi-KDA's `2,839.2 tok/s`) and **`3,263.2 tok/s`** at 68M (**`2.93×`** over eager `1,114.3 tok/s`). On Apple M1 MPS (`B=1`), lifted 16K AnchorKDA decode from `8.62 → 36.40 tok/s` (`4.2×`) at 68M and `4.40 → 25.44 tok/s` (`5.8×`) at 164M.

A retrospective check of the [sampled 1K training curves](../rung2_gpu/run_stage3_chinchilla.py) compares the actual AnchorKDA measurement near 900M tokens with KDA near 1B. For seed 42 the earlier AnchorKDA point beat both final KDA scores at 9.5% lower training cost. For seed 137 it beat English but missed code by 0.0021 bpb at 8.9% lower cost. These 16-batch measurements do not support a reliable 10% cost saving across seeds. Training time excludes evaluation and setup.

## Decision

Keep the quality result, the 3-seed matched-init direct-gradient / negative-gate-sign findings ([`option_b_results.json`](option_b_results.json)), and the RTX 4090 / Apple M1 `FastKDADecoder` benchmarks ([`decode_bench_cuda.json`](decode_bench_cuda.json), [`decode_bench.json`](decode_bench.json)) in the main paper. Archive the later damage and replay work as supporting research. Scaling beyond 164M (1.5B tokens), fresh Log-N-only training runs, long-context mid-training for retrieval, and CUDA Graphs / fused Triton decode kernels remain the main open follow-up directions.

Run `python3 -m paper.kda_evidence` from the repository root for the per-pair numbers, and `python3 paper/verify_tables.py` for the table and checkpoint audit. The [research timeline](../lab/TIMELINE.md) preserves negative results and earlier studies.
