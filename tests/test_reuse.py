import json
import unittest

import numpy as np
import torch

from paper.archive_probes.depth_probe import CUTS, cut
from paper.archive_probes.reuse_probe import (
    ARMS,
    HERE,
    SEEDS,
    intervene,
    make,
    masks,
    predict,
    schedule,
)
from paper.archive_probes.reuse_results import (
    compare,
    depth_results,
    interaction,
    taps_results,
    training,
)


class ReuseTest(unittest.TestCase):
    def test_mask(self):
        for seed in SEEDS:
            v = masks(seed)
            self.assertEqual(v.shape, (240, 2, 1, 1, 1))
            self.assertEqual((v == 0).sum().item(), 120)
            self.assertEqual(v.mean().item(), 0.75)
            self.assertTrue(
                torch.equal(
                    schedule("missing", seed), schedule("blocked_missing", seed)
                )
            )
            self.assertEqual(v.mean().item(), schedule("steady", seed).mean().item())

    def test_matching(self):
        x = torch.arange(258).view(2, 129) % 256
        with torch.no_grad():
            for seed in SEEDS:
                base, ref = make("base", seed)
                want = predict(base, x)
                for arm in ARMS[1:]:
                    model, sha = make(arm, seed)
                    self.assertEqual(sha, ref)
                    with intervene(model.blocks[0], schedule(arm, seed)[0]):
                        self.assertTrue(torch.equal(want, predict(model, x)))

    def test_masked_source_preserves_other_paths(self):
        m, _ = make("signed", SEEDS[0])
        b = m.blocks[0]
        with torch.no_grad():
            for layer in (m.blocks[1], m.blocks[3]):
                layer.gates_proj_v0.bias.fill_(1)
            x = torch.arange(258).view(2, 129) % 256
            expected = predict(m, x)
            with intervene(b, torch.tensor([0.0, 1.0])[:, None, None, None]):
                masked = predict(m, x)
            with cut([b, m.blocks[1], m.blocks[3]], [1, 2]):
                removed = predict(m, x)
            self.assertFalse(torch.equal(expected, removed))
            self.assertTrue(torch.equal(masked[0], removed[0]))
            self.assertTrue(torch.equal(masked[1], expected[1]))
            self.assertTrue(torch.equal(expected, predict(m, x)))

    def test_partition(self):
        for a, b in (("early", "late"), ("odd", "even")):
            self.assertEqual(sorted(CUTS[a] + CUTS[b]), list(range(1, 9)))
            costs = {a: 1, b: 2, "all": 4}
            self.assertEqual(interaction(costs, a, b), 1)

    def test_false_resilience(self):
        # A smaller relative penalty caused only by a worse intact score must fail.
        v = {
            a: {s: np.ones((8, 2)) for s in ("0.0", "0.5", "1.0", "0.75")} for a in ARMS
        }
        v["signed"]["0.0"] += 1
        v["missing"]["0.0"] += 1
        v["missing"]["1.0"] += 0.1
        result = compare(v)
        self.assertGreater(result["missing_reduction"]["both"]["avg"], 0)
        self.assertFalse(result["decisions"]["resilience"])

    def test_source_has_no_future_input(self):
        from paper.archive_probes.taps_probe import equalize, rebuild

        m, _ = make("signed", SEEDS[0])
        b = m.blocks[0]
        with torch.no_grad():
            x = m.tok_emb(torch.arange(16)[None])
            state = b.init_state(1, x.device)
            s, c, p = rebuild(b, x, state)
            self.assertTrue(torch.equal(s, b.forward_parallel(x, state)[2]))
            self.assertTrue(torch.equal(c[:, :, 0], s[:, :, 0]))
            z = x.clone()
            z[:, 5] *= -1
            alt = rebuild(b, z, state)
            for original, changed, indices in zip(
                (s, c, p), alt, ([5, 6, 7, 8], [5], [6, 7, 8])
            ):
                affected = (
                    (original != changed).any(-1).any(1)[0].nonzero().flatten().tolist()
                )
                self.assertEqual(affected, indices)
            a, d = equalize(s, c, p)
            torch.testing.assert_close((s - a).norm(dim=-1), (s - d).norm(dim=-1))
            self.assertTrue(torch.equal(a[:, :, 0], s[:, :, 0]))
            self.assertTrue(torch.equal(d[:, :, 0], s[:, :, 0]))

    def test_artifacts(self):
        if not (HERE.resolve().parents[1] / "rung2_gpu/runs/hold200/code.json").is_file():
            self.skipTest("requires local training cache under rung2_gpu/runs/")
        s = json.loads((HERE / "reuse_summary.json").read_text())
        self.assertEqual(training(), s["training"])
        self.assertEqual(depth_results(), s["depth"])
        self.assertEqual(taps_results(), s["taps"])


class TestSteady(unittest.TestCase):
    def test_seed_and_document_separation(self):
        from paper.archive_probes import steady_probe as study

        self.assertFalse(set(study.SEEDS) & set(SEEDS))
        self.assertEqual(len(set(study.SEEDS)), 8)
        manifest = json.loads((HERE / "route_manifest.json").read_text())["manifest"]
        for d in ("code", "eng"):
            prior = json.loads((HERE / f"reuse_{d}.json").read_text())["ids"]
            self.assertFalse(set(prior) & set(manifest["clip_" + d]["ids"]))

    def test_confirmation(self):
        from paper.archive_probes.steady_results import confirm

        s = json.loads((HERE / "steady_summary.json").read_text())
        self.assertEqual(s, confirm())
        a = s["ordinary_cost"]["both"]["avg"]
        b = s["cut_saving"]["both"]["avg"]
        self.assertAlmostEqual(a + b, s["penalty_change"]["both"]["avg"])


class TestLocalSource(unittest.TestCase):
    def test_exact_source_and_derivatives(self):
        from paper.archive_probes.local_probe import simplify
        from paper.archive_probes.taps_probe import rebuild

        m, _ = make("signed", SEEDS[0])
        b = m.blocks[0]
        x = m.tok_emb(torch.arange(16)[None])
        state = b.init_state(1, x.device)
        original, _, source = b.forward_parallel(x, state)
        expected = rebuild(b, x, state)[1]
        simplify(m, "current")
        y, _, cur = b.forward_parallel(x, state)
        self.assertTrue(torch.equal(y, original))
        self.assertTrue(torch.equal(expected, cur))
        self.assertFalse(torch.equal(source, cur))
        w = b.conv_w
        (g,) = torch.autograd.grad(cur.sum(), (w,))
        self.assertEqual(torch.count_nonzero(g[:, :3]).item(), 0)
        self.assertGreater(torch.count_nonzero(g[:, 3]).item(), 0)
        self.assertFalse(b.qkv_proj._forward_hooks)

    def test_gate_removal(self):
        from paper.archive_probes.local_probe import simplify

        m, _ = make("signed", SEEDS[0])
        with torch.no_grad():
            for i in (1, 3):
                m.blocks[i].gates_proj_v0.bias.fill_(0.25)
            x = torch.arange(32)[None]
            with cut([m.blocks[i] for i in (0, 1, 3)], (1,)):
                expected = predict(m, x)
            simplify(m, "late")
            self.assertTrue(torch.equal(predict(m, x), expected))
            self.assertEqual(sum(p.numel() for p in m.parameters()), 520216)

    def test_archived_local(self):
        from paper.archive_probes.local_results import summarize

        self.assertEqual(
            summarize(), json.loads((HERE / "local_summary.json").read_text())
        )

    def test_second_local(self):
        from paper.archive_probes.local_results import summarize

        self.assertEqual(
            summarize(True), json.loads((HERE / "current_summary.json").read_text())
        )
