"""Exploratory balanced swap on LAMBADA prompts. No training or changes to the benchmark."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import tiktoken
import torch

from paper.preflight_slices import interval
from paper.tier_a_causal_suite import HOLDOUT_CACHE, _clear_mem, _load_verified_model, _pick_device

HERE = Path(__file__).parent


def select(items, enc, n=128):
    # Choose one distractor uniformly for each eligible passage before seeing any logits.
    # Require title-case single BPE words, each appearing exactly once as a whole word.
    rng = np.random.default_rng(20261212)
    cases = []
    for index, text in enumerate(items):
        context, word = text.strip().rsplit(" ", 1)
        if not re.fullmatch(r"[A-Z][a-z]{2,}", word):
            continue
        ids = enc.encode_ordinary(context)
        target = enc.encode_ordinary(" " + word)
        if len(target) != 1 or len(ids) > 160 or target[0] not in ids:
            continue
        if ids + target != enc.encode_ordinary(text.strip()):
            continue
        options = {}
        for pos, token in enumerate(ids):
            w = enc.decode([token])
            if not re.fullmatch(r" [A-Z][a-z]{2,}", w):
                continue
            if len(re.findall(r"(?<!\w)" + w[1:] + r"(?!\w)", context, re.I)) != 1:
                continue
            if ids.count(token) != 1 or (pos+1 < len(ids) and re.match(r"\w", enc.decode([ids[pos+1]]))):
                continue
            options[token] = pos
        a = target[0]
        if a not in options or len(options) < 2:
            continue
        b = int(rng.choice([x for x in options if x != a]))
        orig, alt = ids, ids.copy()
        i, j = options[a], options[b]
        alt[i], alt[j] = b, a
        if enc.encode_ordinary(enc.decode(alt)) != alt:
            continue
        assert sorted(orig) == sorted(alt)
        cases.append((index, i, j, a, b, orig, alt))
    if len(cases) < n:
        raise ValueError(f"{len(cases)} eligible items, need {n}")
    sample = rng.choice(len(cases), n, replace=False)
    return len(cases), [cases[i] for i in sample]


@torch.no_grad()
def score(key, cases, device):
    model, info = _load_verified_model(key, device)
    values = []
    for start in range(0, len(cases), 4):
        rows = cases[start:start+4]
        prompts = [seq for row in rows for seq in row[-2:]]
        x = torch.zeros((len(prompts), 160), dtype=torch.long)
        for bi, prompt in enumerate(prompts):
            x[bi, :len(prompt)] = torch.tensor(prompt)
        end = torch.tensor([len(p)-1 for p in prompts], device=device)
        idx = torch.arange(len(prompts), device=device)
        # Read only the final non-padding position of each prompt.
        def last_position(module, args):
            return (args[0][idx, end],)
        handle = model.lm_head.register_forward_pre_hook(last_position)
        try:
            pred = model.forward_sequence(x.to(device), state=None)[0].float().cpu()
        finally:
            handle.remove()
        for i, (_, _, _, a, b, _, _) in enumerate(rows):
            values.append((pred[2*i:2*i+2, a] - pred[2*i:2*i+2, b]).tolist())
    del model
    _clear_mem(device)
    return info["sha256"], np.array(values)


def summarize(v):
    return {"original_margin": interval(v[:,0]), "reversed_margin": interval(-v[:,1]),
            "half_change": interval((v[:,0]-v[:,1])/2),
            "correct_order_both": float(np.mean((v[:,0]>0) & (v[:,1]<0)))}


def order_effects(out):
    _, i, j = np.asarray(out["indices_and_positions"]).T
    effects = {}
    for key in out["pairs"]:
        a, b = [np.array(out["models"][role+"_"+key]["original_and_swap_margin"])
                for role in ("anchor", "kimi")]
        def both(v):
            return ((v[:,0] > 0) & (v[:,1] < 0)).astype(float)
        change = (a[:,0] - a[:,1] - b[:,0] + b[:,1]) / 2
        effects[key] = {}
        for label, ix in (("all", i != j), ("answer_later", i > j), ("answer_earlier", i < j)):
            effects[key][label] = dict(n=int(ix.sum()), half_change=interval(change[ix]),
                                       joint_preference_pp=interval(100*(both(a)-both(b))[ix]))
    return effects


def run():
    path = HOLDOUT_CACHE.with_name("tier_a_lambada.json")
    data = json.loads((HERE / "tier_a_results.json").read_text())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == data["tier_a_lambada.json_sha256"]
    eligible, cases = select(json.loads(path.read_text()), tiktoken.get_encoding("gpt2"))
    print("Eligible", eligible, "sample", len(cases), flush=True)
    device = _pick_device()
    out = dict(eligible=eligible, device=str(device), torch=str(torch.__version__), source_sha256=sha,
               indices_and_positions=[c[:3] for c in cases], seed=20261212, models={}, pairs={})
    for key in data["a6_lambada"]["pairs"]:
        values = {}
        for role in ("kimi", "anchor"):
            name = role + "_" + key
            digest, v = score(name, cases, device)
            assert digest == data["a6_lambada"]["pairs"][key][role + "_sha256"]
            values[role] = v
            out["models"][name] = dict(sha256=digest, summary=summarize(v), original_and_swap_margin=v.tolist())
            print(name, summarize(v), flush=True)
        delta = values["anchor"] - values["kimi"]
        out["pairs"][key] = interval((delta[:,0]-delta[:,1])/2)
        print(key, out["pairs"][key], flush=True)
    out["by_order"] = order_effects(out)
    return out


if __name__ == "__main__":
    result = run()
    (HERE / "preflight_swap.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
