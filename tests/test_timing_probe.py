import copy
import pytest
import torch

from paper.archive_probes.timing_probe import (aligned, mode, run_arm, TimingProbe, FULL, LATE)


@pytest.mark.parametrize("extra,active", [([1.,2.], True), ([-3.,2.], False), ([0.,3.], False)])
def test_adaptive_geometry(extra, active):
    raw = torch.tensor([1.,3.],requires_grad=True)
    ordinary = torch.tensor([2.,0.])
    direct = torch.tensor(extra)
    decisions = []
    reuse = aligned(raw,decisions)
    assert torch.equal(raw,reuse)
    (raw@ordinary+reuse@direct).backward()
    total = ordinary+direct
    want = total*ordinary.norm()/total.norm() if active else ordinary
    assert decisions==[active]
    torch.testing.assert_close(raw.grad,want)


def test_same_forward_across_feedback_schedules():
    torch.manual_seed(684)
    model = TimingProbe("gdn","signed")
    model.decisions = []
    for gate in model.gates:
        torch.nn.init.normal_(gate.weight,std=.05)
    ids = torch.randint(0,256,(1,32))
    y = model(ids)
    for arm in FULL[1:]+LATE:
        for step in (1,120,121,240,241,360):
            model.mode = mode(arm,step,120)
            torch.testing.assert_close(y,model(ids),rtol=0,atol=0)
    assert sum(mode("early_direction",s,120)=="direction" for s in range(1,361)) == 120


def test_replay_and_branch_state():
    torch.manual_seed(5)
    x = torch.randint(0,256,(6,2,33))
    dev = {"code": x[1],"eng":x[0]}
    main,state = run_arm("detached",117,x,dev)
    original = copy.deepcopy(state)
    for arm in LATE+("detached",):
        row,_ = run_arm(arm,117,x,dev,state)
        assert row["switch"]==main["switch"]
        assert row["tail"]==main["tail"]==row["batches"]
        if arm=="detached":
            assert row["scores"]==main["scores"]
            assert row["periods"]==main["periods"][-1:]
        torch.testing.assert_close(state,original,atol=0,rtol=0)
    adaptive,_=run_arm("adaptive",117,x,dev)
    assert all(0<=p["active"]<=2 for p in adaptive["periods"])


def test_paired_estimate_is_positive_for_reduced_loss():
    from paper.archive_probes.timing_results import contrast
    def score(x):
        return {"domains":{"code":x+.25,"eng":x-.25},"final":x}
    runs = {i:{"a":score(i), "b":score(i+d)} for i,d in enumerate([1.,2.,3.,4.,5.,6.])}
    x = contrast(runs,"a","b")
    assert x["avg"]==x["code"]==x["eng"]==3.5
    assert x["wins"]==6
    assert x["lo"]==pytest.approx(1.53669,abs=1e-4)
    assert x["hi"]==pytest.approx(5.46331,abs=1e-4)
    reverse = contrast(runs,"b","a")
    assert reverse["hi"]==pytest.approx(-x["lo"])
    assert reverse["wins"]==0


def test_audit_catches_changed_scores_and_tail(monkeypatch):
    from paper.archive_probes import timing_results as results
    monkeypatch.setattr(results, "SEEDS", (71,))
    monkeypatch.setattr(results, "N", 1)
    group = {}
    for arm in FULL+LATE:
        late = arm in LATE
        group[arm] = dict(start=240 if late else 0, params=513648 if arm=="base" else 514812,
                          tail="suffix", batches="suffix" if late else "all",
                          init="init", initial=1., switch=1., scores={"code":[1.],"eng":[3.]},final=2.,
                          periods=[dict(end=end,clipped=0,update_norm=1.,active=2 if arm=="adaptive" else None)
                                   for end in ([360] if late else [120,240,360])])
    results.audit({71:group})
    for key,value in [("tail","other"),("scores",{"code":[1.2],"eng":[3.]})]:
        changed = copy.deepcopy(group)
        changed["late_direction"][key] = value
        with pytest.raises(ValueError):
            results.audit({71:changed})
