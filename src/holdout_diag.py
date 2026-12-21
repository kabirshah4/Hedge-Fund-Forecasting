"""R10c diagnostic: why the 2026Q3 holdout gain fell between the late-filings build and the on-time build.
Trains the frozen holdout model on each build's training data and scores each build's holdout rows
(2x2 cross), on the funds common to both. Output: experiments/holdout_diag.csv"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
ROOT = Path(__file__).resolve().parent.parent
os.environ["SAMPLE"] = "advho"; sys.path.insert(0, str(ROOT / "src"))
import baselines as B
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
dirs = {"late": ROOT / "data/_backup_ho_latebuild_20261221/processed_advho", "ontime": ROOT / "data/processed_advho"}
D = {}
for k, d in dirs.items():
    T = pd.read_parquet(d / "features.parquet")
    tr = T[T.period <= B.TRAIN_END]; va = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
    ho = T[T.period == pd.Timestamp("2026-09-30")]
    m = lgb.train(P, lgb.Dataset(tr[B.FEATURES], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[B.FEATURES], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    maj = tr.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax())
    D[k] = dict(m=m, maj=maj, ho=ho, ntrain=len(tr))
common = sorted(set(D["late"]["ho"].fund) & set(D["ontime"]["ho"].fund))
rows = []
for mk in D:
    for hk in D:
        ho = D[hk]["ho"]; ho = ho[ho.fund.isin(common)]
        fid = ho["fund_id"]
        pr = D[mk]["m"].predict(ho[B.FEATURES], num_iteration=D[mk]["m"].best_iteration).argmax(1)
        y = ho.y.to_numpy(); base = ho.fund.map(D[hk]["maj"]).to_numpy() == y
        pf = pd.DataFrame({"f": ho.fund.to_numpy(), "m": pr == y, "b": base}).groupby("f").mean() * 100
        rows.append({"model_trained_on": mk, "holdout_rows_from": hk, "funds": len(pf), "positions": len(ho),
                     "habit": pf.b.mean(), "model": pf.m.mean(), "gain": (pf.m - pf.b).mean()})
for k in D:
    rows.append({"model_trained_on": k, "holdout_rows_from": "(training rows)", "positions": D[k]["ntrain"]})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments/holdout_diag.csv", index=False); print(R.to_string(index=False))
only = set(D["late"]["ho"].fund) - set(D["ontime"]["ho"].fund); print("funds only in late build:", only)
