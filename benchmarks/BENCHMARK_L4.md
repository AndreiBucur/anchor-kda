# Steady decoding on an NVIDIA L4

[Saved measurements](../paper/results/decode_bench_cuda_v2.json) · [Benchmark](decode.py) · [Paper, Appendix E](../paper/anchor_kda.pdf)

At batch 16 and 16,384 tokens, the earlier 164M Anchor model decoded at 724.65 tokens/s with absorption. Kimi reached 764.82 tokens/s with the same optimization. Each speedup compares a model with its own eager implementation.

| Model | Eager tok/s | Absorbed tok/s | Eager peak MiB | Absorbed peak MiB | Greedy agreement |
|---|---:|---:|---:|---:|---:|
| 68M Kimi | 313.84 | 1,022.41 | 1,701.9 | 626.7 | 125/128 |
| 68M Anchor | 308.01 | 963.17 | 1,702.2 | 626.8 | 124/128 |
| 164M Kimi | 155.22 | 764.82 | 3,070.7 | 1,343.4 | 125/128 |
| 164M Anchor | 154.37 | 724.65 | 3,071.1 | 1,343.8 | 124/128 |

## What was measured

- NVIDIA L4, CUDA 13.0, PyTorch 2.14.1+cu130, bf16. Kimi then Anchor at each size, rotating mode order. Median aggregate throughput over three trials after eight warmup steps and 48 timed greedy steps per trial.
- A random 1K prefill supplied the recurrent endpoint. The harness tiled only the MLA history. It freed staging caches before timing. These measurements omit real 16K prefill, conversion and first-token latency.
- The 164M Anchor steady peak fell by 56.2%. Including conversion, the synthetic peak fell by 6.4%. At batch one and 16K, holding both weight sets raised steady allocation by 52.6 MiB.
- Greedy agreement uses eight random teacher-forced tokens per row against eager decoding. Across all shapes, absorbed bf16 agreed on 95.4% of 3,200 decisions. Algebraic equivalence in real arithmetic does not guarantee identical generated text.

## Repeat with external weights

The checkpoint root must contain `rung2_gpu/stage3_ckpts` and `rung2_gpu/stage4_ckpts` with the four files and hashes listed under `pairs` in the saved measurements. Run from the repository root with a fresh output filename.

```bash
python3 -m benchmarks.decode --device cuda --dtype bf16 \
  --ctx-lens 1024,4096,8192,16384 --batch-sizes 1,8,16 \
  --warmup-steps 8 --decode-steps 48 --trials 3 \
  --ckpt-root /path/to/checkpoints --out runs/l4.json
```

The earlier [RTX 4090 record](../paper/results/decode_bench_cuda.json) used unequal cache lifetimes. Its peak-memory comparison was withdrawn.
