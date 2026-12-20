"""Replay the frozen rank ensemble. No labels or trained models required for test."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
TARGET = "Will_Buy_EV"
HASH = {
    "local": "891f494efe63b992ada0d4548528547210f8511d907c6dd10c8c089783f82439",
    "extended": "b564ba824f5866b10b695f60b2001edd1ceb3064f251718282feb08cbd0d7e15",
    "anchor": "6c5390bf80642f7608adb6dc80c0428e72f8acf695c6629d0cc69a590d345306",
    "linear": "a91e92e4cf5b263f6bfdefbbe5f770943ee24d6adcad1258387f111dfcba3a15",
    "transfer": "1633902f8d4aa43380e06056372a8ba51ee9185d6d32e250a473867c0d0829f4",
}


def midpoint(values):
    return (rankdata(values, nan_policy="raise") - 0.5) / len(values)


def stages(data):
    n = len(data["id"])
    # Integer double ranks retain ties exactly. XGB used endpoint ranks historically.
    u = {k: (data[k] - 1) / (2 * n) for k in data if k != "id"}
    yield "local", .4*u["base"] + .4*u["control"] + .2*u["realmlp"]
    weights = {"glm": .5, "base": .2, "control": .2, "realmlp": .1}
    extended = sum(w * ndtri(u[k]) for k, w in weights.items())
    yield "extended", extended
    anchor = .8 * midpoint(extended) + .2 * (data["xgb"] / (2*n))
    yield "anchor", anchor
    for name in ("linear", "transfer"):
        yield name, .95 * midpoint(anchor) + .05 * u[name]


def replay(train=None):
    split = "oof" if train else "test"
    with np.load(ROOT / "ranks" / f"{split}.npz", allow_pickle=False) as data:
        ids = data["id"]
        start, n = (0, 668665) if train else (668665, 286571)
        np.testing.assert_array_equal(ids, np.arange(start, start+n))
        if train:
            from sklearn.metrics import roc_auc_score
            frame = pd.read_csv(train, usecols=["id", TARGET]).set_index("id")
            if not frame.index.is_unique:
                raise ValueError("Duplicate training IDs")
            y = frame.loc[ids, TARGET].map({"Yes": 1, "No": 0})
        for name, scores in stages(data):
            if train:
                print(name, f"{roc_auc_score(y, scores):.10f}")
                continue
            table = pd.DataFrame({"id": ids, TARGET: rankdata(scores) / n})
            # Match Windows exports even on Linux.
            payload = table.to_csv(index=False, lineterminator="\r\n").encode()
            digest = hashlib.sha256(payload).hexdigest()
            print(name, digest)
            if digest != HASH[name]:
                raise ValueError(f"{name} checksum mismatch")
            out = ROOT / "outputs"
            out.mkdir(exist_ok=True)
            (out / f"{name}.csv").write_bytes(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, help="Recompute OOF AUC using competition train.csv")
    replay(parser.parse_args().train)
