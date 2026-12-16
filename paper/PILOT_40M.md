# Matched 68M pilot at 40M tokens

**Decision.** Keep the signed, static and detached comparisons through 200M tokens. The signed gate improved development loss on both seeds. The largest new finding is that blocking the direct gradient through the reused value removed most of the gain. Repeat the comparison before making a claim about the full training horizon.

## Results

All eight runs reached step 1,220 (39,976,960 token presentations each). The primary development score averages the Python and English means equally. Within a domain, it averages the loss in bits per byte on the final 512 target tokens of 64 packed 1K windows. Lower is better.

| Run | Seed | Arm | 13.1M | 20.0M | 40.0M | 40M Python | 40M English |
|---|---:|---|---:|---:|---:|---:|---:|
| B01 | 42 | Baseline KDA | 1.46788 | 1.28730 | 1.16274 | 0.85552 | 1.46997 |
| B02 | 42 | Signed dynamic | 1.45324 | 1.27207 | 1.14661 | 0.83797 | 1.45524 |
| B07 | 42 | Static signed | 1.46582 | 1.28443 | 1.15481 | 0.84401 | 1.46561 |
| D01 | 42 | Signed dynamic, reused value detached | 1.46554 | 1.28592 | 1.15797 | 0.84799 | 1.46795 |
| B03 | 137 | Baseline KDA | 1.47020 | 1.29071 | 1.16296 | 0.85302 | 1.47290 |
| B04 | 137 | Signed dynamic | 1.45719 | 1.27480 | 1.14695 | 0.83261 | 1.46129 |
| B08 | 137 | Static signed | 1.46932 | 1.29042 | 1.16173 | 0.84902 | 1.47444 |
| D02 | 137 | Signed dynamic, reused value detached | 1.46975 | 1.28387 | 1.15874 | 0.84490 | 1.47258 |

At 40M the signed gate reduced loss by 0.01614 and 0.01601 bpb. The detached arm passes the same first-layer values forward but stops gradients through their direct reuse. At equal weights, predictions agree. The two training trajectories can then diverge. Dividing the detached-minus-signed gap by the baseline-minus-signed gap gives **70.4% and 73.7%**. These are descriptive ratios of differences. They do not establish that a specific fraction of learning is mediated by the gradient path. The static variant recovered 49.1% and 7.7% of the gain respectively.

Both signed runs also beat the controls at 20M. All arms started with equal first-step losses within seed. The signed and detached initial gradient norms differed by at most 0.00016 on CUDA despite zero-initialized gates. Exact CPU forward parity and a gradient check after opening the gates passed. Treat the GPU trajectories as numerically matched within the recorded precision, with shared initial tensors and data verified by hash.

## What happens when earlier text changes?

Each domain contributes 32 documents paired into 16 reciprocal donor pairs. These are distinct from the packed development windows. The real and unrelated 4K inputs share their last 1K and all scored targets. The shifted 1K input applies the same query scaling positions as the last 1K of the long input. Values below are differences of differences, signed model minus baseline, in bpb.

| Seed | Domain | Unrelated minus shifted short | Unrelated minus real | Real minus ordinary short |
|---|---|---:|---:|---:|
| 42 | Python | −0.00857 | −0.00796 | −0.00233 |
| 42 | English | −0.00214 | −0.00149 | −0.00058 |
| 137 | Python | −0.01603 | −0.00936 | −0.00859 |
| 137 | English | −0.00814 | −0.00684 | −0.00123 |

The signed model incurred a smaller penalty for unrelated history in all four comparisons. Replacing the donor with real text helped both models, with a smaller change for the signed model. This supports an interference hypothesis. It leaves selective retrieval unresolved. Detaching retained a similar donor penalty, within 0.0019 bpb of signed in all four cells, despite its worse packed scores. A follow-up should vary donors, quantify the effect of artificial splices, and evaluate on fresh documents.

## Scope and reproducibility

- The [pilot protocol](../rung2_gpu/TIER_B.md) uses the local KDA hybrid, common initialization, batches, optimizer and 1B-token schedule. Only gate treatment differs. The training stream contains 505,004,485 Python and 505,000,305 English tokens, sampled with replacement. CUDA BF16 scores are for screening. The validation stream begins with the previously examined Tier A examples. These results have two training seeds and no independent final test split.
- The [audited results](pilot_results.json) include per-span values, progress records, data digests and comparisons. Run `python3 -m paper.pilot_results rung2_gpu/runs/pilot40` from the repository root to verify the raw artifacts. The local run directory (`rung2_gpu/runs/pilot40/`) contains eight restart files, train and validation caches, the source snapshot, package versions and the cleanup receipt. These large files are excluded from Git. Restart parity was tested on a miniature CPU job. The paid runs were uninterrupted.
- One Secure Cloud RTX 4090 ran for 85.2 minutes including setup and retrieval. The $0.89 hourly rate implies **$1.26 estimated compute** under a $2 cap. The API key did not grant billing access. Termination and absence were verified. The measured aggregate rate excluding each first step was about 74.2k tokens/s, including intermediate checks.
- Continuing all eight arms to step 6,103 needs another 1.280B token presentations, about $4.26 in training time at the measured rate. Budget roughly $5–$6 with setup, transfers and validation. Pause the baseline and signed jobs at 200M explicitly before doing this. The current resume command targets 1B for those four jobs. The remaining original 20-run plan after crediting its six completed prefixes would require about 8.56B tokens, roughly $28.52 before overhead. The detached arms are additional. Protect the main three-seed comparison if the total budget stays at $25–$30.
