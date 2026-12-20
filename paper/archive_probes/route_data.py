"""Reconstruct prior validation pool then reserve disjoint panels for the route study."""
import json
import sys
import numpy as np
import tiktoken
from paper.archive_probes.transfer_probe import CACHE, LENGTH, digest, data

OUT = CACHE/"route"
SIZES = {"clip":256, "screen":48, "confirm":96}


def build(domain):
    from datasets import load_dataset
    from rung2_gpu.run_plan1_58m import _is_val_hash
    enc = tiktoken.get_encoding("gpt2")
    old = json.loads((CACHE/"hold200"/f"{domain}.json").read_text())
    prefix = np.fromfile(CACHE/"pilot40/data"/f"val_{domain}.bin", dtype=np.uint16)
    assert digest(prefix)==old["source_validation_sha256"]
    prior = set(old["long_keys"]+old["packed_keys"]+json.loads((CACHE/"timing"/f"{domain}.json").read_text())["ids"])
    rows = load_dataset(old["dataset"], old["config"], split="train", streaming=True)
    names = ("repo_name","path","content") if domain=="code" else ("id","url","text")
    training = data()[0].tobytes()
    seen, contents, windows = set(),set(),set()
    samples = {p:[] for p in SIZES}
    ids = {p:[] for p in SIZES}
    offset = 0
    for row in rows:
        identity = row.get(names[0]) or row.get(names[1])
        txt = row.get(names[2]) or ""
        if len(txt)<120 or not identity or not _is_val_hash(str(identity)):
            continue
        key = digest(str(identity).encode())
        raw = txt.encode()
        sha = digest(raw)
        if offset<len(prefix):
            seq = enc.encode_ordinary(txt)+[enc.eot_token]
            assert np.array_equal(seq,prefix[offset:offset+len(seq)])
            offset += len(seq)
            seen.add(key)
            contents.add(sha)
            continue
        if prior:
            prior.discard(key)
            seen.add(key)
            contents.add(sha)
            continue
        if key in seen or sha in contents or len(raw)<129:
            continue
        p = next(p for p in SIZES if len(samples[p])<SIZES[p])
        if p=="clip":
            start = (len(raw)-129)//2
            span = raw[start:start+129]
            if span in training:
                continue
            sample = np.frombuffer(span,dtype=np.uint8)
        else:
            tokens = enc.encode_ordinary(txt)
            if len(tokens)<129:
                continue
            start = (len(tokens)-129)//2
            sample = np.array(tokens[start:start+129],dtype=np.uint16)
            span = enc.decode_bytes(sample.tolist())
            if span in training:
                continue
        if span in windows:
            continue
        windows.add(span)
        contents.add(sha)
        seen.add(key)
        samples[p].append(sample)
        ids[p].append(key)
        if all(len(samples[n])==count for n,count in SIZES.items()):
            break
    assert not prior and offset==len(prefix)
    assert all(len(samples[n])==count for n,count in SIZES.items())
    OUT.mkdir(exist_ok=True)
    for p in SIZES:
        mat = np.stack(samples[p])
        np.save(OUT/f"{p}_{domain}.npy",mat)
        meta = dict(ids=ids[p],sha256=digest(mat),dataset=old["dataset"],prefix_tokens=offset)
        (OUT/f"{p}_{domain}.json").write_text(json.dumps(meta)+"\n")
        print(domain,p,len(ids[p]),digest(mat),flush=True)


def panel(name):
    result = {}
    for d in ("code","eng"):
        old = json.loads((CACHE/"hold200"/f"{d}.json").read_text())
        excluded = set(old["long_keys"]+old["packed_keys"]+json.loads((CACHE/"timing"/f"{d}.json").read_text())["ids"])
        for p,n in SIZES.items():
            meta = json.loads((OUT/f"{p}_{d}.json").read_text())
            assert len(set(meta["ids"]))==n and not excluded.intersection(meta["ids"])
            excluded.update(meta["ids"])
            if p==name:
                mat = np.load(OUT/f"{name}_{d}.npy")
                assert digest(mat)==meta["sha256"] and mat.shape==(n,129)
                result[d] = mat
    assert set(result)=={"code","eng"}
    return result


if __name__=="__main__":
    build(sys.argv[1])
