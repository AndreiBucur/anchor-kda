import json
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from paper.archive_probes.route_probe import combine,intervene,matched_edits,HERE
from paper.archive_probes.route_audit import scan
from paper.archive_probes.route_results import paired,clip_results,route_results


class TestRoute(unittest.TestCase):
    def test_scaling_only_changes_source(self):
        x,state,value=torch.ones(2),object(),torch.arange(4.)
        b=SimpleNamespace(forward_parallel=lambda:(x,state,value))
        for scale in (0.,.5,1.):
            with intervene(b,scale):
                y,s,v=b.forward_parallel()
                self.assertIs(y,x)
                self.assertIs(s,state)
                torch.testing.assert_close(v,scale*value)
            self.assertIs(b.forward_parallel()[-1],value)

    def test_geometry_is_local(self):
        r=torch.tensor([[[[3.,4.],[1.,0.]],[[0.,1.],[5.,0.]]]])
        m=torch.tensor([[[[-8.,6.],[0.,3.]],[[6.,0.],[0.,-1.]]]])
        for kind,source,size in (("norm",r,m),("direction",m,r)):
            v=combine(r,m,kind)
            torch.testing.assert_close(v.norm(dim=-1),size.norm(dim=-1))
            torch.testing.assert_close(torch.cosine_similarity(source,v,dim=-1),torch.ones_like(r[...,0]))
            for a,b in [(r,0*m),(0*r,m)]:
                self.assertTrue(torch.isfinite(combine(a,b,kind)).all())
        with self.assertRaises(ValueError):
            combine(r,m,"bad")

    def test_scan_on_boundaries_and_whitespace(self):
        rng=np.random.default_rng(42)
        train=rng.integers(0,50257,1000,dtype=np.uint16)
        train[400:570]=220
        windows=np.stack([train[i:i+129] for i in (0,99,100,430,871,0)])
        windows[-1,10:12]=windows[-1,10:12][::-1].copy()
        self.assertEqual(scan(train,windows,100),[0,1,2,3,4])

    def test_matched_distance(self):
        r=torch.tensor([[3.,4.],[-1.,0.],[0.,0.],[0.,1.],[2.,.01]])
        m=torch.tensor([[0.,2.],[2.,0.],[2.,0.],[0.,0.],[1.,0.]])
        a,b=matched_edits(r,m)
        torch.testing.assert_close(a.norm(dim=-1),m.norm(dim=-1))
        torch.testing.assert_close((a-m).norm(dim=-1),(b-m).norm(dim=-1))
        torch.testing.assert_close(b[:,0]*m[:,1],b[:,1]*m[:,0])
        torch.testing.assert_close(a[1:4],m[1:4])
        self.assertGreater(a[0,0].item(),0)
        self.assertGreater(b[0,1].item(),2)

    def test_constant_gain(self):
        from rung15.sota_2026_models import fast_chunkwise_kda
        g=torch.Generator().manual_seed(7)
        q,k,v=[torch.randn(2,3,16,8,generator=g) for _ in range(3)]
        k=torch.nn.functional.normalize(k,dim=-1)
        alpha=torch.full_like(q,.9)
        beta=torch.full_like(q[...,0],.4)
        def run(x):
            return fast_chunkwise_kda(q,k,x,alpha,beta,torch.zeros(2,3,8,8),chunk_size=8)[0]
        gains=torch.tensor([.5,2.,4.])[None,:,None,None]
        y=run(v)
        torch.testing.assert_close(run(gains*v),gains*y)
        self.assertFalse(torch.allclose(run(alpha.cumprod(2)*v),alpha.cumprod(2)*y))

    def test_paired_resampling(self):
        x=np.arange(20).reshape(2,10)
        values=paired(np.stack([x,-x]))
        self.assertEqual(values["mean"]["lo"],0)
        self.assertEqual(values["mean"]["hi"],0)
        self.assertGreater(values["42"]["lo"],0)

    def test_archived_scores(self):
        result=json.loads((HERE/"route_summary.json").read_text())
        self.assertEqual(result["clip"],clip_results())
        for name,age in (("screen",40),("screen",200),("confirm",200),("distance",40),("distance",200)):
            observed=route_results(name,age)
            self.assertEqual(result[f"{name}_{age}"],observed)
            self.assertEqual(result[f"{name}_{age}_clean"],route_results(name,age,True))
            for s,row in observed.items():
                if s not in ("geometry","matched"):
                    for seed in ("42","137","mean"):
                        self.assertAlmostEqual(row["excess"][seed]["avg"],
                            observed["1.0"]["benefit"][seed]["avg"]-row["benefit"][seed]["avg"])

class TestMatchedStarts(unittest.TestCase):
    def test_initial_logits(self):
        from paper.archive_probes.clip_probe import model_for,ARMS,SEEDS,model_hash
        x=torch.arange(256).view(2,128)
        with torch.no_grad():
            for seed in SEEDS:
                models=[model_for(seed,arm) for arm in ARMS]
                self.assertEqual(len(set(map(model_hash,models))),1)
                for m in models[1:]:
                    self.assertTrue(torch.equal(m(x),models[0](x)))
