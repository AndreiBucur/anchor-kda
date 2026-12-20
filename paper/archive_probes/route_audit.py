"""Audit ID partitions and exact 129-token matches in the original training cache."""
import json
from pathlib import Path
import numpy as np
from paper.archive_probes.route_data import panel, SIZES, OUT
from paper.archive_probes.transfer_probe import CACHE, digest
from rung2_gpu.continuation import digest as file_sha


def scan(train,windows,step=2**21):
    # Filter on 4 spaced tokens, verify every candidate including chunk edges.
    def key(a,b,c,d):
        return (((a.astype(np.int32)*4123 + b)*2671 + c)*3767 + d) & ((1<<22)-1)
    offsets=(0,windows.shape[1]//3,2*windows.shape[1]//3,windows.shape[1]-1)
    idx={}
    mask=np.zeros(1<<22,dtype=bool)
    for i,k in enumerate(key(*(windows[:,j] for j in offsets))):
        idx.setdefault(k,[]).append(i)
        mask[k]=True
    # Whitespace is common at all four offsets in Python. Require an
    # identical token sum too before an expensive full comparison.
    sums=np.zeros(1+65535*windows.shape[1],dtype=bool)
    sums[windows.sum(axis=1)]=True
    hits=set()
    for start in range(0,len(train)-windows.shape[1]+1,step):
        stop=min(start+step,len(train)-windows.shape[1]+1)
        keys=key(*(train[start+j:stop+j] for j in offsets))
        candidates=np.flatnonzero(mask[keys])
        prefix=np.empty(len(keys)+windows.shape[1],dtype=np.uint32)
        prefix[0]=0
        np.cumsum(train[start:stop+windows.shape[1]-1],dtype=np.uint32,out=prefix[1:])
        totals=prefix[candidates+windows.shape[1]]-prefix[candidates]
        for offset in candidates[sums[totals]]:
            pos=start+offset
            for i in idx[keys[offset]]:
                if train[pos+2]==windows[i,2] and np.array_equal(train[pos:pos+len(windows[i])],windows[i]):
                    hits.add(i)
    return sorted(map(int,hits))


def audit():
    manifest={}
    ids=[]
    windows=[]
    for p in SIZES:
        matrices=panel(p)
        for d in ("code","eng"):
            name=f"{p}_{d}"
            entry=json.loads((OUT/(name+".json")).read_text())
            ids.extend(entry["ids"])
            manifest[name]=entry
            if p!="clip":
                windows.extend(matrices[d])
    assert len(set(ids))==len(ids)==800
    path=CACHE/"pilot40/data/train.bin"
    sha=file_sha(path)
    assert sha==json.loads((CACHE/"pilot40/verified.json").read_text())["data/train.bin"]
    train=np.memmap(path,dtype=np.uint16,mode="r")
    matrix=np.stack(windows)
    assert len(np.unique(matrix,axis=0))==len(matrix)
    matches=scan(train,matrix)
    out=dict(manifest=manifest,train_sha256=sha,train_length=len(train),matches=matches)
    Path(__file__).with_name("route_manifest.json").write_text(json.dumps(out,indent=2)+"\n")
    print(len(ids),len(matrix),len(train),matches)


if __name__=="__main__":
    audit()
