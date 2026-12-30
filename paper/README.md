# Reading and checking the paper

[PDF](anchor_kda.pdf) · [LaTeX](anchor_kda.tex) · [References](references.bib) · [Training recipe](../experiments/README.md) · [Artifact checksums](SHA256SUMS)

## Start with the two contrasts

The first comparison asks whether the feedback matters. At 200M tokens, Signed beats Detached by **0.01672 bits per byte**. Both architectures read the same values given identical weights. Detaching changes how the weights evolve. The second comparison asks whether the whole connection earns its place. Signed beats the baseline by **0.01548 bits per byte**. Detached ends close to baseline.

The matched experiment uses three seeds. The bootstrap in Section 3 describes uncertainty over evaluation text conditional on the trained models. With three seeds, even three same-direction differences give a two-sided sign-test p-value of 0.25.

| Paper | Evidence | What to check |
|---|---|---|
| Figure 1 | [Window scores](results/trajectory.json) · [Plotter](verification/trajectory.py) | Same 512 targets in each window at 40M, 120M and 200M tokens |
| Table 1 | [Five arms](results/option_b_results.json) · [Convex control](results/convex_200m.json) | Mean of two domain means per seed. The convex gate changes initialization and scales down the recipient value |
| Section 3 | [Exhaustive scan](results/overlap_audit_exact.json) · [Sample replay](audits/original/sampled.json) · [Filtered results](audits/original/filtered.json) | Exact matches of 129 tokens. Shorter and semantic overlap remain possible |
| Table 2 | [Continuation measurements](results/continuation_results.json) · [Intervention code](../experiments/gradient_controls.py) | The four checkpoint comparisons share two training histories |
| Tables 3–4 | [Validation documents](results/clean_validation_16k.json) · [Exact retrieval](results/swla_niah_200m_signed.json) | Same targets under short, real and foreign prefixes. Lower loss alone does not establish improved distant recall |
| Appendix A | [Scaling records](results/scaling/) · [RoPE control](results/rope_tf_1b.json) | Earlier bundled changes include learned query scaling and a wider write-rate range |
| Appendix B | [Stepwise ablation](results/scaling/) · [Factorial controls](results/factorial_2x2_200m.json) · [Representations](results/v0_mechanism_200m.json) · [Centered correlations](audits/original/heads.json) | Separate architecture effects from exploratory associations |
| Appendices C–D | [Frozen interventions](results/tier_a_results.json) · [Single-doc 16K](results/clean_single_doc_68m_164m.json) · [Validation 16K](results/clean_validation_16k.json) · [LAMBADA slices](results/preflight_slices.json) · [LAMBADA masks](results/lambada_groups.json) · [Zero-shot evaluation](results/zeroshot_eval.json) · [Retrieval](results/swla_niah.json) | Archived checkpoint comparisons have different controls from Table 1 |
| Appendix E | [L4 report](../benchmarks/BENCHMARK_L4.md) · [Raw trials](results/decode_bench_cuda_v2.json) | Steady allocation and conversion peaks answer different questions |
| Discussion | [Transfer study](archive_probes/TRANSFER_RESULTS.md) | Small models gave mixed outcomes across training recipes |

## Reproduce the summaries

Run from the root with Python 3.11.4+ and a C compiler for scanner tests.

```bash
python3 -m pip install -e ".[dev]"
bash scripts/reproduce.sh
python3 -m pytest -q
```

The reproduction script validates the manifests, reconstructed table cells and selected numerical statements, recomputes Figure 1 from window scores, checks the recorded paired comparisons and runs the paper tests. Several tests deliberately alter one cell or claim and require rejection. The implementation tests separately exercise causality, gradients, restart behavior and incremental decoding.

No GPU, model downloads or training corpus are needed after installation. These checks cannot regenerate the original predictions. A report of 0/5 external checkpoint files is normal for a public checkout. To require the five earlier checkpoint hashes, run `bash scripts/verify_paper.sh --checkpoints /path/to/archive` with the historical `rung2_gpu/stage{3,4,5}_ckpts` folders under that root.

## Figures and manuscript

```bash
python3 scripts/review.py plot
python3 scripts/diagrams.py
python3 scripts/build_paper.py
```

The first command redraws the trajectory. The second generates Figures 2 and 3. The last requires Tectonic and either Poppler's pdftotext or macOS PDFKit with Swift. It compiles from a clean directory, rebuilds from the source archive, checks the PDF, then verifies an extracted reviewer ZIP. Outputs are the PDF here and two archives in `dist/`. The source tarball includes the bibliography, compiled bibliography and all figure assets.

## Audit history

The [original audit files](audits/original/) document the earlier manuscript and implementation. The [complete historical manifest](audits/original.sha256) lists all 25 records, including internal review notes and a coverage report omitted from the public export. The [numerical replay](audits/revision-b028f95/README.md) documents the FP16 normalization and GDN fixes. Current overlap results use stride one. The historical stride-64 scan missed matches. The revised L4 protocol supersedes the older RTX 4090 memory comparison.

The [review driver](../scripts/review.py) recreates the original relative paths in a temporary directory, including import adapters for the frozen suite. Each exported original record is checked against the historical manifest. The Tier A evaluation source also retains its original bytes. Historical references to old commits or private caches describe the earlier workspace. The adapters run against today's public implementation.

For individual checks, export a disposable workspace and run commands there.

```bash
python3 scripts/review.py export --destination /tmp/anchor-review
cd /tmp/anchor-review
python3 paper/verify_tables.py
python3 -m paper.level1_eval --verify
python3 -m paper.overlap_audit --verify
```

The compact reviewer ZIP contains the inputs for the numerical checks listed in its own guide. The full repository also includes the implementation, tests and original audit. Training data, model weights, optimizer states and some individual task records are external.

## Additional evidence

- The [primary contrast](verification/feedback.py) reconstructs Signed minus Detached from 256 windows in each domain, preserving the pairing across seeds. It draws 32 blocks of eight windows per domain with replacement, using NumPy seed 20261217 and 10,000 replicates. This interval describes sensitivity to the validation sample. It cannot establish performance across future training seeds.
- The [switch logs](results/switch_logs.json) contain interval clipping fractions, training signatures, logged losses and endpoint scores for the 16 interventions and their eight control segments. [Extraction code](../scripts/extract_switches.py) records original log digests. The verifier checks the first forward loss where both logs contain it (step 1,221), endpoint signatures, zero clipping and paired effects. The main run did not log step 5,951.
- The [gradient probe](results/gradient_update_probe.json) used eight 128-token windows on each of four 40M checkpoints. These exploratory ratios describe a different window length from the interventions. [Gradient preflight](results/preflight_gradient.json) · [Gate checks](results/preflight_gates.json) · [Geometry](results/geometry_check.json) · [Prefix checks](results/preflight_prefix.json) · [Swap checks](results/preflight_swap.json)
- [Earlier single-document results](results/clean_single_doc_68m_164m.json) support Table 11. The [early MPS timings](results/decode_bench.json) are historical diagnostics. See the [L4 report](../benchmarks/BENCHMARK_L4.md) for the current throughput protocol.

The verification modules use the exported layout. For external historical trees, use `--ckpt-root` with `paper.swla_niah`, `paper.zeroshot_eval` or `paper.v0_mechanism_200m`. The representation audit also accepts `--hold-dir`. The overlap rebuild accepts `--archive-root` containing the old validation cache and run directories. The transfer probe accepts `--data-root` containing `data/train.bin` and `hold200/`. For a new training run, use the [independent evaluation workflow](../experiments/README.md#score-new-checkpoints).
