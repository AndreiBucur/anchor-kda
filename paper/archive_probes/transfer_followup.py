"""Run only the exploratory training-only path under the hybrid optimizer."""
import argparse
import json
from pathlib import Path

import torch

from paper.archive_probes.transfer_probe import SEEDS, batches, data, digest, train


def run(reference, output, data_root=None):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(3)
    study = json.loads(reference.read_text())
    reference_rows = study.pop("runs")
    if not (study["optimizer"] == "MuonAdamW" and study["torch"] == str(torch.__version__)):
        raise ValueError('Check failed: study["optimizer"] == "MuonAdamW" and study["torch"] == str(torch.__version__)')
    pool, dev = data(data_root)
    if not (study["data"] == {"train": digest(pool), **{d: digest(t.numpy()) for d, t in dev.items()}}):
        raise ValueError('Check failed: study["data"] == {"train": digest(pool), **{d: digest(t.numpy()) for d, t in dev.items()}}')
    rows = study["runs"] = {}
    for seed in SEEDS:
        inputs = batches(pool, seed)
        for family in ("transformer", "gdn"):
            tag = f"{family}_{seed}"
            ref = reference_rows[tag]["base"]
            row, _ = train(family, "backward", seed, inputs, dev, muon=True)
            row["batch_hash"] = digest(inputs.numpy())
            for key in ("init", "batch_hash", "initial_loss", "params"):
                if not (ref[key] == row[key]):
                    raise ValueError((tag, key))
            rows[tag] = {"backward": row}
            print(tag, "backward", round(row["final"], 6), round(row["seconds"], 2), flush=True)
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(study, allow_nan=False)+"\n")
            tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("transfer_muon.json"))
    parser.add_argument("--out", type=Path, required=True, help="New results file")
    parser.add_argument("--data-root", type=Path, help="Directory containing data/train.bin and hold200")
    args = parser.parse_args()
    run(args.reference, args.out, args.data_root)
