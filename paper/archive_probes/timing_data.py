"""Fresh ID-held-out documents after the pilot and continuation pools."""
import json
import sys
import numpy as np
import tiktoken
from paper.archive_probes.transfer_probe import CACHE, LENGTH, digest, data

OUT = CACHE/"timing"
N = 256


def build(domain):
    from datasets import load_dataset
    from rung2_gpu.run_plan1_58m import _is_val_hash
    enc = tiktoken.get_encoding("gpt2")
    old = json.loads((CACHE/"hold200"/f"{domain}.json").read_text())
    prefix = np.fromfile(CACHE/"pilot40/data"/f"val_{domain}.bin", dtype=np.uint16)
    assert digest(prefix) == old["source_validation_sha256"]
    prior = set(old["long_keys"] + old["packed_keys"])
    rows = load_dataset(old["dataset"], old["config"], split="train", streaming=True)
    names = ("repo_name","path","content") if domain=="code" else ("id","url","text")
    training = data()[0].tobytes()
    seen, contents, windows = set(), set(), set()
    offset, samples, ids = 0, [], []
    for row in rows:
        identity = row.get(names[0]) or row.get(names[1])
        txt = row.get(names[2]) or ""
        if len(txt)<120 or not identity or not _is_val_hash(str(identity)):
            continue
        key = digest(str(identity).encode())
        raw = txt.encode()
        sha = digest(raw)
        if offset < len(prefix):
            tokens = enc.encode_ordinary(txt) + [enc.eot_token]
            assert np.array_equal(tokens, prefix[offset:offset+len(tokens)])
            offset += len(tokens)
            seen.add(key)
            contents.add(sha)
            continue
        if key in prior:
            prior.remove(key)
            seen.add(key)
            contents.add(sha)
            continue
        if prior or key in seen or sha in contents or len(raw)<LENGTH+1:
            continue
        start = (len(raw)-LENGTH-1)//2
        span = raw[start:start+LENGTH+1]
        if span in windows or span in training:
            continue
        seen.add(key)
        contents.add(sha)
        windows.add(span)
        ids.append(key)
        samples.append(np.frombuffer(span, dtype=np.uint8))
        if len(ids)==N:
            break
    assert offset==len(prefix) and not prior and len(ids)==N
    OUT.mkdir(exist_ok=True)
    array = np.stack(samples)
    np.save(OUT/f"{domain}.npy",array)
    meta = dict(ids=ids,sha256=digest(array),prefix_tokens=offset,dataset=old["dataset"])
    (OUT/f"{domain}.json").write_text(json.dumps(meta)+"\n")
    print(domain, len(ids), meta["sha256"], flush=True)


if __name__=="__main__":
    build(sys.argv[1])
