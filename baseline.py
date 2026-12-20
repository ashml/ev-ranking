"""Standalone CPU experiment on the competition files."""
import argparse
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from blend import ROOT, TARGET


def run(folder, rounds):
    tr = pd.read_csv(folder / "train.csv")
    te = pd.read_csv(folder / "test.csv")
    y = tr.pop(TARGET).map({"Yes": 1, "No": 0})
    train_ids, test_ids = tr.pop("id"), te.pop("id")
    print("Positive share", y.mean(), "Missing cells", tr.isna().sum().sum(),
          "Repeated profiles", tr.duplicated().sum())
    for col in tr.select_dtypes(exclude="number"):
        tr[col] = tr[col].astype("category")
        te[col] = te[col].astype(tr[col].dtype)
    for x in (tr, te):
        x["stations"] = x.Charging_Stations_Near_Home + x.Charging_Stations_Near_Work
        x["income_per_car"] = x.Annual_Income_USD / (1 + x.Number_of_Cars_Owned)
        x["home_gap"] = x.Daily_Commute_km * x.Home_Charging_Possible.eq("No")
    oof = np.full(len(tr), np.nan)
    test = np.zeros(len(te))
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for fold, (fit, valid) in enumerate(cv.split(tr, y)):
        model = lgb.LGBMClassifier(n_estimators=rounds, learning_rate=.06, num_leaves=31,
                                   random_state=42, n_jobs=4, deterministic=True,
                                   force_col_wise=True, verbosity=-1)
        model.fit(tr.iloc[fit], y.iloc[fit])
        oof[valid] = model.predict_proba(tr.iloc[valid])[:, 1]
        test += model.predict_proba(te)[:, 1] / cv.n_splits
        print(fold, roc_auc_score(y.iloc[valid], oof[valid]), flush=True)
    print("OOF", roc_auc_score(y, oof))
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"id": train_ids, "oof": oof}).to_csv(out / "baseline_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, TARGET: test}).to_csv(out / "baseline.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=type(ROOT))
    parser.add_argument("--rounds", default=300, type=int)
    args = parser.parse_args()
    run(args.folder, args.rounds)
