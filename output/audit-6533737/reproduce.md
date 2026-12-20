# How to repeat the checks

These diagnostics target commit `6533737ec5ccbe1c64e6e3ae4d29b86c7681d70b`. Keep the audit directory under output, or point O at the extracted folder. Run from the repository root with its Python dependencies and a C compiler. Use ordinary Python with assertions enabled. Keep regenerated outputs separate from original evidence.

## Public inputs

```bash
O=output/audit-6533737
D=$(mktemp -d)
python3 "$O/aggregate.py" > "$D/aggregate.json"
python3 "$O/test_scanner.py"
PYTHONPATH=. python3 "$O/kernels.py"
PYTHONPATH=. python3 "$O/numerics.py"
python3 paper/verify_tables.py
python3 paper/audit_tier_a.py
python3 -m pytest -v tests/
```

[Aggregate checks](aggregate.py) use the public JSON with no trained weights. [Kernel comparison](kernels.py) evaluates gradients and forward outputs against a direct scan, then exercises the public factories. [Numerical probes](numerics.py) print diagnostic values including failures on the reviewed code. Finishing the script is not a pass criterion. Compare with [random-input observations](kernels.txt) and [stress cases](numerics.txt). Exact floats vary by backend. For a corrected implementation, the large-input normalization should agree with the FP32 reference within FP16 rounding. Repeated-input GDN should agree with the direct recurrence.

## Private archive

The following commands require the local anchor_kda_archive folder, trusted weights, zstd, and the original Tier A holdout in the checkout. The archive is not bundled. Set ARCHIVE to its directory. Tests may require several GB of RAM. The MPS part uses Apple hardware.

```bash
python3 "$O/rescan.py" --archive "$ARCHIVE" > "$D/report.json"
cmp "$D/report.json" "$O/report.json"
python3 "$O/exposure.py" "$ARCHIVE" > "$D/sampled.json"
cmp "$D/sampled.json" "$O/sampled.json"
python3 "$O/filtered.py" "$ARCHIVE" > "$D/filtered.json"
PYTHONPATH=. python3 "$O/heads.py" "$ARCHIVE" > "$D/heads.json"
PYTHONPATH=. python3 "$O/numerics.py" --checkpoint rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt --gdn-checkpoint rung2_gpu/stage5_ckpts/anchor_gdn_s42_final.pt
python3 paper/verify_tables.py --require-checkpoints
```

[Exact scan](rescan.py) uses [a rolling index with full equality checks](overlap129.c) and [paired document resampling](sensitivity.py). The reviewed [report](report.json) records input hashes and matching row IDs. The replay, filtered-score and within-head scripts read those saved masks. Check for matching inputs first. [Stream replay](exposure.py) uses the sampler and byte layout at rung2_gpu/train_cuda.py lines 150–155 and run_tier_b.py lines 85–100. The scan covers every 129-token subsequence inside each sampled 1,025-token input plus target row. [Block analysis](filtered.py) applies shared bootstrap weights to paired differences. [Head analysis](heads.py) uses actual block outputs and gate activations for the saved signed, convex and static runs.

## Boundaries of this review

The review follows the main 26-page manuscript, its equations, six figures, training and evaluation path, cited tables, main model and decoder, CI, packaging, prior work and strategy. It includes independent code reading at the cited lines, execution of the full test suite across two environments with different archive access, and selective reanalysis of archived scores, tokens and weights. It is not a statement that all 413 tracked files, legacy studies or every bibliography entry received exhaustive manual review. There was no CUDA rerun, new pretraining, paid service, release or external submission. CPU and MPS findings apply to their tested paths. An exact training-data match is evidence of repeated content, not by itself evidence that a model memorized it.
