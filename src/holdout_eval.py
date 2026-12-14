"""Frozen 2026Q3 holdout, step 3 (pre-registered 2026-12-14). Method frozen at commit efff73e:
baselines.py features and LightGBM settings, trained on <= 2020 with early stopping on 2021, per-fund
majority baseline from training. Scored only on the never-before-seen quarter 2026Q3.
Primary: mean per-fund gain over habit (fund-bootstrap 95% CI). Secondary: within-fund-quarter AUC;
sensitivity excluding stocks with a detected 2026Q3 split. Usage: python holdout_eval.py adv|main
Output: experiments/holdout_2026q3_<base>.csv"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
base = sys.argv[1] if len(sys.argv) > 1 else "adv"
import os
os.environ["SAMPLE"] = f"{base}ho"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as B  # noqa: E402

T = pd.read_parquet(ROOT / "data" / f"processed_{base}ho" / "features.parquet")
L = pd.read_parquet(ROOT / "data" / f"processed_{base}ho" / "labels.parquet", columns=["fund", "cusip", "period", "split_source"])
tr = T[T.period <= B.TRAIN_END]; va = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
ho = T[T.period == pd.Timestamp("2026-09-30")].merge(L, on=["fund", "cusip", "period"], how="left")
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
m = lgb.train(P, lgb.Dataset(tr[B.FEATURES], tr.y, categorical_feature=["fund_id"]), 2000,
              valid_sets=[lgb.Dataset(va[B.FEATURES], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
maj = tr.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax()); glob = int(tr.y.value_counts().idxmax())
rows = []
for name, D in [("all holdout positions", ho), ("excluding detected-split stocks", ho[ho.split_source != "detected"])]:
    pr = m.predict(D[B.FEATURES], num_iteration=m.best_iteration)
    y = D.y.to_numpy(); f = D.fund.to_numpy()
    hit = pr.argmax(1) == y; hb = D.fund.map(maj).fillna(glob).to_numpy() == y
    pf = pd.DataFrame({"f": f, "m": hit, "b": hb}).groupby("f").mean() * 100
    d = (pf.m - pf.b).to_numpy(); rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    E = pd.DataFrame({"f": f, "y": y, "s": pr[:, 2] - pr[:, 0]}); E = E[E.y != 1]; E["b"] = (E.y == 2).astype(int)
    au = pd.Series({k: roc_auc_score(g.b, g.s) for k, g in E.groupby("f") if g.b.nunique() == 2 and len(g) >= 4})
    ba = [au.to_numpy()[rng.integers(0, len(au), len(au))].mean() for _ in range(2000)]
    rows.append({"set": name, "positions": len(D), "funds": len(pf), "habit_acc": pf.b.mean(), "model_acc": pf.m.mean(),
                 "gain": d.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "median_gain": np.median(d),
                 "within_auc": au.mean(), "auc_lo": np.percentile(ba, 2.5), "auc_hi": np.percentile(ba, 97.5),
                 "label_share": D.y.map({0: "SELL", 1: "HOLD", 2: "BUY"}).value_counts(normalize=True).round(3).to_dict()})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "experiments" / f"holdout_2026q3_{base}.csv", index=False)
