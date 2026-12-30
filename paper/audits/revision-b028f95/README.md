# AnchorKDA revision checks

20 December 2026 · Apple M1 · PyTorch 2.11.0 · No model training or paid compute

The pre-fix checkpoint at commit `b028f95` contains the original [numerical failures](../original/numerics.txt). These results use the revised implementation. They are correctness diagnostics, without a throughput claim.

| Check | Before | After |
|---|---:|---:|
| FP16 RMSNorm output maximum for one 309 among 767 ones | 0 | 27.609375 (FP32 reference 27.602169) |
| Scalar GDN final state, 64 repeated keys | −131.664 | 0.98839712 (analytic 0.98839708) |
| 68M trained GDN, chunk 64, mismatched greedy decisions on three repeated tokens | 70 of 192 | 0 of 192 |
| 164M FP16 prefill, all-zero rows on 1,024 random tokens | 77 | 0 |
| 164M FP16 decode, all-zero rows per mode after a 32-token prompt | 6 of 8 | 0 of 8 |

[CPU results](cpu.txt) · [Kernel and derivative comparisons](kernels.txt) · [MPS results](mps.txt) · [Regression tests](../../../tests/test_anchor_numerics.py)

The MPS run checked eager, fused and absorbed decoding. Each mode scored eight teacher-forced steps after a 32-token prompt and 38 greedy steps each at 1K and tiled 16K. All 252 outputs were finite and nonzero. The 16K case repeats a 1K cache. This does not test a true 16K prefill or establish numerical parity on CUDA. An initial unsynchronized attempt was stopped under memory pressure. The completed replay synchronizes each step and checks finiteness. The MPS transcript also contains the common CPU checks from the original audit driver.

The [new overlap report](../../results/overlap_audit_exact.json) was rebuilt twice from the 1.01B-token reference archive. The reports were byte-identical. The [validation-only pool manifest](validation_only.json) records the source offsets and token hashes of 18 Python and seven English sequences with no exact 129-token match to that reference. Two local builds produced the same pool digest. No supplemental data were streamed, and no new model scores were computed during this December 20 M1 replay. A subsequent L4 evaluation ([clean_validation_16k.json](../../results/clean_validation_16k.json), reported in Table 3 and Appendix C) scored ten models on this exact validation-only pool. The manuscript's 18/19 sensitivity analysis in Appendix B uses filtered original predictions, a different selection.

## Reproduction

Run in an [exported reviewer workspace](../../README.md#audit-history) with the archived local files. The first command also works without a checkpoint if the optional argument is removed.

```bash
PYTHONPATH=. python3 output/audit-6533737/numerics.py --gdn-checkpoint rung2_gpu/stage5_ckpts/anchor_gdn_s42_final.pt
PYTHONPATH=. python3 output/audit-6533737/kernels.py
PYTHONPATH=. python3 output/revision-b028f95/replay_mps.py
python3 -m paper.overlap_audit --rebuild
```

To reconstruct the validation-only pool with local files and a C compiler, use a temporary destination.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from paper.clean_long_eval import build_clean_single_doc_pool

data = Path("rung2_gpu/runs/pilot40/data")
with TemporaryDirectory() as tmp:
    manifest = build_clean_single_doc_pool(
        data / "train.bin", data / "val_code.bin", data / "val_eng.bin",
        Path(tmp) / "validation_only.npz", stream_extra_eng=False,
    )
    expected = json.loads(Path("output/revision-b028f95/validation_only.json").read_text())
    assert manifest == expected
```
