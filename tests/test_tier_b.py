import json

import numpy as np
import torch

from rung2_gpu.eval_suite import _load_checkpoint_model
from rung2_gpu.eval_tier_b import spans_from_validation
from rung2_gpu.run_tier_b import plan, train, MemmapTokenStream


def test_matched_prefix_and_checkpoint_reload(tmp_path):
    assert len(plan()) == 20
    stream = MemmapTokenStream(None, 4096)
    digests = set()
    for tag in ("B01", "B02", "B07", "B10", "B13", "B16", "B19"):
        train(tag, tmp_path, stream, 4096, True)
        row = json.loads((tmp_path / tag / "progress.jsonl").read_text().splitlines()[1])
        digests.add((row["lr_scale"], row["batch_sha256"], row["shared_sha256"]))
        model, _ = _load_checkpoint_model(tmp_path / tag / "step2.pt", torch.device("cpu"))
        x = torch.arange(16)[None, :]
        with torch.no_grad():
            y = model.forward_sequence(x, state=None)[0]
        assert torch.isfinite(y).all()
        if tag in ("B07", "B10"):
            blk = next(b for b in model.blocks if getattr(b, "use_gated_v0", False))
            gate = blk.value_gate(torch.randn(1, 16, blk.d_model))
            if tag == "B07":
                assert torch.equal(gate[:, 0], gate[:, -1])
            else:
                assert torch.all((gate > 0) & (gate < 1))
    assert len(digests) == 1


def test_do_not_mix_documents_in_single_doc_pool(tmp_path):
    class Bytes:
        eot_token = 99
        @staticmethod
        def decode_bytes(ids):
            return bytes(ids)
    path = tmp_path / "val.bin"
    np.array([1]*12 + [99] + [2]*4 + [99] + [3]*8 + [99], dtype=np.uint16).tofile(path)
    data = spans_from_validation(path, Bytes(), count=2, size=6)
    assert len(data["packed"]) == 2
    assert data["single_doc"] == [{"tokens": [3]*6, "target_bytes": 6}]
