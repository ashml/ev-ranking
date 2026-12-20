"""Optional export from the original experiment directory."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

root = Path(sys.argv[1])
dest = Path(__file__).parent / "ranks"
dest.mkdir(exist_ok=True)
for split in ("test", "oof"):
    parents = pd.read_parquet(root / f"kaggle/final_compact21/inputs/parents_{split}.parquet")
    ranks = {"id": parents.id.to_numpy(dtype="int32")}
    for name in ("base", "control", "realmlp", "glm", "xgb"):
        ranks[name] = parents[name]
    for folder, name in [("zoom_linear", "linear"), ("donor_lgb", "transfer")]:
        frame = pd.read_parquet(root / f"artifacts/notebook21_final_compact_v2/{folder}/{split}.parquet")
        frame = frame.set_index("id").loc[parents.id]
        ranks[name] = frame.prediction
    for name in ranks.keys() - {"id"}:
        ranks[name] = (2 * rankdata(ranks[name], nan_policy="raise")).astype("int32")
    np.savez_compressed(dest / f"{split}.npz", **ranks)
