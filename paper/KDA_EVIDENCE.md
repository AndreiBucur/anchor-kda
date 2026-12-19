# What AnchorKDA already demonstrates

18 December 2026 · [Main study](README.md) · [Research timeline](../lab/TIMELINE.md) · [Recompute the comparisons](kda_evidence.py)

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

## 18 December 2026 verification & mechanistic additions

Six additional audited studies (all folded into [`anchor_kda.pdf`](anchor_kda.pdf) and verified by `paper/verify_tables.py`) strengthen the attribution and address overlap, OOD, and retrieval caveats directly:
- **Zero-overlap single-document 1K→16K (`clean_single_doc_68m_164m.json`, `overlap_audit.json`):** Filtering cross-repo duplicates (`129`-token exact match vs. `train.bin`) yields `19` Python and `20` English pure single documents (`0` `<|endoftext|>` boundaries). Under common fixed Log-$N$ at 16K, AnchorKDA beats Kimi-KDA across all 4 scale×domain cells (`-0.05935` / `-0.03703` bpb at 68M; `-0.01699` / `-0.03821` at 164M), with `+0.195–0.326` bpb real-vs-foreign 16K context gain.
- **Standardized OOD zero-shot suite (`zeroshot_eval.json`):** WikiText-103 test perplexity drops `-5.45%` at 68M (`63.75 → 60.28`) and `-5.41%` at 164M (`48.70 → 46.07`); 68M gains on PIQA (`+2.45 pp`, `p=0.0048`) and standard-prompt HellaSwag 2K (`+2.45 pp`, `p=0.0014`), while 164M PIQA/HellaSwag and all ARC-Easy/WinoGrande contrasts are statistical ties (`p ≥ 0.21`).
- **Training-free SWLA + fixed Log-$N$ NIAH (`swla_niah.json`):** Rescues NoPE-trained Kimi-KDA 16K NIAH from `0.0%` (`11.36–11.72` NLL) to `5.6%` (`5.46` NLL, 68M) and `14.4%` (`5.29` NLL, 164M), empirically validating Liu et al. (2026, `arXiv:2610.10114`), while exposing negative interaction when replacing AnchorKDA's learned affine Log-$N$ at 1K.
- **15-checkpoint 3-seed $v_0$ mechanism audit & RWKV-7 convex `[0,1]` comparison (`v0_mechanism_200m.json`, `convex_200m.json`):** Expanding to 6 arms × 3 seeds (18 checkpoints) confirms Layer-0 centered Roy–Vetterli effective rank tracks Table 10 loss linearly (`r = -0.964`; `+30.3%`, `25.71 → 33.49`) while token anisotropy falls `-33.2%` (`0.3958 → 0.2642`) and deeper KDA layers perform online redundancy cancellation (`corr(g_t, cos(v_raw, v0)) = -0.155`, cross-term `-0.152`). RWKV-7's exact `[0,1]` convex interpolation (`C01–C03`) captures `68.6%` (`1.00095`, trailing signed `tanh` on `3/3` seeds by `-0.00486` bpb), leaves Layer-0 anisotropy unchanged (`0.3983`), and learns positive `corr(g_t, cos) = +0.068` on `3/3` seeds.
- **Param-matched 68M 1.0B-token RoPE+YaRN Transformer++ (`rope_tf_1b.json`):** Training-free YaRN rescues native RoPE 16K divergence (`1.5829 → 0.6734` Code 16K packed; `2.8554 → 0.6423` Code 16K leak-free single-doc), yet 68M AnchorKDA leads across the board at `11.8×` smaller 16K state (`48.6` vs `576.0 MiB`): `-0.0756 bpb` leak-free 16K Code, `-0.0568 bpb` 16K English, `-15.0%` WikiText-103 PPL (`60.28` vs `70.93`), `+2.31 pp` full LAMBADA (`17.76%` vs `15.45%`), and higher PIQA/HellaSwag/ARC-E.
- **Three-seed clean 2×2 matched-init factorial (`factorial_2x2_200m.json`):** Across all three seeds (`42, 137, 2026`; `12` checkpoints `B01–B06, B13–B18`, 200M tokens, zero $\beta \in (0,2)$, zero RNG shift), 1K gains are nearly additive (`94.3%` $v_0$, `7.9%` learned Log-$N$, interaction `+0.000372`). At 16K on pure zero-overlap single docs, replacing learned slopes with fixed Log-$N$ improves `12/12` Log-$N$-trained cells, signed $v_0$ cuts loss by **`-0.0356` Code / `-0.0159` Eng** under common fixed Log-$N$ (`3/3` seeds, CIs excluding zero), and **`v_0`-only + fixed Log-$N$** (`0.6781 / 1.5060`) matches native trained `signed_logn` (`0.6801 / 1.5046`) without 1K calibration shift.

## Decision

Keep the quality result, the 3-seed matched-init direct-gradient / negative-gate-sign / RWKV-7 convex / 18-checkpoint mechanistic findings ([`option_b_results.json`](option_b_results.json), [`convex_200m.json`](convex_200m.json), [`v0_mechanism_200m.json`](v0_mechanism_200m.json)), the param-matched 1.0B RoPE+YaRN Transformer++ comparison ([`rope_tf_1b.json`](rope_tf_1b.json)), the 3-seed clean 2×2 factorial ([`factorial_2x2_200m.json`](factorial_2x2_200m.json)), the zero-overlap single-doc / OOD zero-shot / SWLA studies, and the RTX 4090 / Apple M1 `FastKDADecoder` benchmarks ([`decode_bench_cuda.json`](decode_bench_cuda.json), [`decode_bench.json`](decode_bench.json)) in the main paper. Archive the later damage and replay work as supporting research. Scaling beyond 164M (1.5B tokens), multi-seed 164M runs, long-context mid-training for retrieval, and CUDA Graphs / fused Triton decode kernels remain the main open follow-up directions.

Run `python3 -m paper.kda_evidence` from the repository root for the per-pair numbers, and `python3 paper/verify_tables.py` for the table and checkpoint audit. The [research timeline](../lab/TIMELINE.md) preserves negative results and earlier studies.
