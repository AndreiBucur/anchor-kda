"""Check the one changed variable against an independent recurrent implementation."""
import pytest
import torch
from torch.nn.functional import normalize

from paper.archive_probes.decay_probe import DecayProbe, log_decay, D, H
from paper.archive_probes.transfer_probe import model_hash
from paper.archive_probes.timing_probe import run_arm


def test_identical_weights_and_geometric_mean():
    torch.manual_seed(33)
    scalar = DecayProbe("scalar","detached")
    torch.manual_seed(33)
    channel = DecayProbe("channel","detached")
    assert model_hash(scalar)==model_hash(channel)
    torch.testing.assert_close(scalar.state_dict(),channel.state_dict(),rtol=0,atol=0)
    x = torch.randn(2,32,D)
    for s,c in zip(scalar.blocks,channel.blocks,strict=True):
        a,b = log_decay(s,x,"scalar"),log_decay(c,x,"channel")
        torch.testing.assert_close(a,b.mean(-1,keepdim=True).expand_as(b))
        assert torch.equal(a,a[...,:1].expand_as(a))
        assert (b.std(-1)>0).all()


@pytest.mark.parametrize("kind",["scalar","channel"])
def test_chunk_output_and_gradient_match_sequential(kind):
    torch.manual_seed(56)
    model = DecayProbe(kind,"signed")
    block = model.blocks[0]
    h = torch.randn(2,17,D,requires_grad=True)
    q,k = (normalize(torch.randn(2,H,17,D//H),dim=-1) for _ in range(2))
    v = torch.randn_like(q,requires_grad=True)
    beta = torch.rand(2,H,17)
    state = torch.randn(2,H,D//H,D//H)
    actual = model.recurrent(block,h,q,k,v,beta,state)
    alpha = log_decay(block,h,kind).exp()
    outputs = []
    for i in range(17):
        key = k[:,:,i,:,None]
        state = alpha[:,:,i,:,None]*state
        residual = v[:,:,i,None,:]-key.transpose(-1,-2)@state
        state = state + beta[:,:,i,None,None]*key*residual
        outputs.append((q[:,:,i,None,:]@state).squeeze(-2))
    reference = torch.stack(outputs,dim=2)
    torch.testing.assert_close(actual,reference,atol=4e-6,rtol=1e-5)
    probe = torch.randn_like(reference)
    for out in (reference,actual):
        grads = torch.autograd.grad((out*probe).sum(),(v,h,block.gates_proj_a.weight))
        if out is reference:
            want = grads
        else:
            torch.testing.assert_close(grads,want,atol=1e-5,rtol=1e-4)


@pytest.mark.parametrize("kind",["scalar","channel"])
def test_branch_replay(kind):
    def factory(_,mode):
        return DecayProbe(kind,mode)
    train = torch.randint(0,256,(6,2,33))
    dev = {"code":train[0],"eng":train[1]}
    main,state = run_arm("detached",17,train,dev,factory=factory)
    replay,_ = run_arm("detached",17,train,dev,source=state,factory=factory)
    assert replay["scores"]==main["scores"]
    assert replay["periods"]==main["periods"][-1:]


def test_interaction_uses_paired_effects():
    from paper.archive_probes.decay_results import interaction
    scalar = {"seeds":[1.,3.,5.,4.,8.,6.],"code":5.,"eng":4.}
    channel = {"seeds":[2.,4.,6.,5.,9.,7.],"code":7.,"eng":4.}
    result = interaction(scalar,channel)
    assert result["seeds"]==[1.]*6
    assert result["avg"]==result["hi"]==result["lo"]==1.
    assert result["code"]==2. and result["eng"]==0.
