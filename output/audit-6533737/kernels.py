import torch

from anchor_kda import FastKDADecoder, create_anchor_gdn, create_anchor_kda
from rung15.fast_ops import fast_chunkwise_deltanet
from rung15.sota_2026_models import fast_chunkwise_kda

torch.set_num_threads(2)
torch.manual_seed(29)
for per_chan in (True, False):
    B, H, L, D, E = 2, 3, 69, 7, 5
    q = torch.nn.functional.normalize(torch.randn(B, H, L, D), dim=-1)
    k = torch.nn.functional.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(B, H, L, E)
    a = 0.3 + 0.69 * torch.rand(B, H, L, *([D] if per_chan else []))
    w = torch.rand(B, H, L) * 2
    init = torch.randn(B, H, D, E)
    args = [x.requires_grad_() for x in (q, k, v, a, w, init)]
    S = init
    outs = []
    for t in range(L):
        prev = S * (a[:, :, t].view(B, H, -1, 1))
        kt = k[:, :, t, :, None]
        S = prev + w[:, :, t, None, None] * kt @ (
            v[:, :, t, None, :] - kt.transpose(-2, -1) @ prev
        )
        outs.append((q[:, :, t, None, :] @ S).squeeze(-2))
    O = torch.stack(outs, 2)
    wdO, wdS = torch.randn_like(O), torch.randn_like(S)
    grad = torch.autograd.grad([O, S], args, [wdO, wdS])
    for C in (7, 16, 64):
        y, z = (fast_chunkwise_kda if per_chan else fast_chunkwise_deltanet)(
            *args, chunk_size=C
        )
        grad2 = torch.autograd.grad([y, z], args, [wdO, wdS])
        print(
            "KDA" if per_chan else "GDN",
            C,
            "fwd",
            float(max((y - O).abs().max(), (z - S).abs().max()).detach()),
            "grad",
            float(max((i - j).abs().max() for i, j in zip(grad, grad2))),
        )
with torch.no_grad():
    for maker in (create_anchor_gdn, create_anchor_kda):
        sample = torch.randint(0, 128, (2, 71))
        kwargs = {
            "vocab_size": 128,
            "d_model": 64,
            "n_layers": 8,
            "n_heads": 4,
            "d_k": 16,
            "d_v": 12,
        }
        for gate in (
            ["signed"]
            if maker == create_anchor_gdn
            else ["signed", "convex", "half_tanh", "positive", "rectified", "static"]
        ):
            kwargs["gate_kind"] = gate
            m = maker("20m", overrides=kwargs)
            for blk in m.blocks:
                if hasattr(blk, "gates_proj_v0"):
                    blk.gates_proj_v0.weight.normal_(0, 0.2)
                if hasattr(blk, "static_gate"):
                    blk.static_gate.normal_(0, 0.2)
            y = m(sample)[0]
            st = None
            outs = []
            for col in sample.T:
                o, st, _ = m.step(col, st)
                outs.append(o)
            print(
                maker.__name__,
                gate,
                "seq/step",
                float((y - torch.stack(outs, dim=1)).abs().max()),
            )
            if maker == create_anchor_kda:
                d = FastKDADecoder(m, max_seq_len=2)
                st = d.init_state(2)
                z = torch.stack([d.step(col, st)[0] for col in sample.T], 1)
                print(gate, "fast", float((y - z).abs().max()))
