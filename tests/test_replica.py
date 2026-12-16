import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rung2_gpu import replicate_feedback as rf
from rung2_gpu import secure_pilot, secure_replica


class TestReplica(unittest.TestCase):
    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = rf.run(root, True)
            self.assertTrue(result["dry"])
            weights = []
            for tag in rf.TAGS:
                file = root / tag / "weights.pt"
                self.assertEqual(
                    rf.digest(file),
                    json.loads((file.parent / "complete.json").read_text())["sha256"],
                )
                x = torch.load(file, map_location="cpu", weights_only=True)
                self.assertNotIn("adam", x)
                self.assertTrue(x["dry_run"])
                self.assertEqual(x["seed"], rf.SEED)
                self.assertEqual(set(x["dev"]), {"0.0", "0.5", "1.0"})
                weights.append(x)
            for key in ("shared_sha256", "batch_sha256", "step", "lr_scale"):
                self.assertEqual(weights[0][key], weights[1][key])
            self.assertNotIn("D03", rf.DETACHED)

    def test_cap_precedes_key_or_network(self):
        with (
            patch.object(secure_pilot.rp, "_load_key") as key,
            patch.object(secure_pilot.rp, "_api") as api,
        ):
            for opts in (["--minutes", "121"], ["--continuation"]):
                with (
                    patch(
                        "sys.argv",
                        [
                            "pilot",
                            "--root",
                            "tmp",
                            "--key-file",
                            "unused",
                            "--replication",
                            *opts,
                        ],
                    ),
                    self.assertRaises(SystemExit),
                ):
                    secure_pilot.main()
            key.assert_not_called()
            api.assert_not_called()
        self.assertIn("replicate_feedback --gpu-root", secure_replica.START)
        self.assertNotIn("-m rung2_gpu.continuation", secure_replica.START)
