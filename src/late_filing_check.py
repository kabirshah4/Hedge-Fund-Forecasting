"""W2 (reviewer request): drop every position whose features use a 13F report (fund-quarter, any of
t-1..t-3) that had any holding filed more than 135 days after its quarter end, i.e. after the
prediction date (late filings and late amendments). Retrain LightGBM (same settings), report gain
over habit on the remaining test rows. Output: <EXP>/late_filing_check.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd
import baselines as B
import build_labels as BL

H = pd.read_parquet(B.PROC / "holdings.parquet", columns=["fund", "period", "filed"])
H = H[H["period"].dt.is_quarter_end]
lag = (pd.to_datetime(H["filed"]) - H["period"]).dt.days
bad = H[lag > 135][["fund", "period"]].drop_duplicates()
bad["q"] = BL.quarter_number(bad["period"])
badset = set(zip(bad.fund, bad.q))
T = pd.read_parquet(B.PROC / "features.parquet")
flag = np.zeros(len(T), bool)
for k in (1, 2, 3):
    flag |= np.array([(f, q - k) in badset for f, q in zip(T.fund, T.q)])
rows = []
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
for name, D in [("all rows", T), ("drop rows using late-filed reports", T[~flag])]:
    tr, va, te = D[D.period <= B.TRAIN_END], D[(D.period > B.TRAIN_END) & (D.period <= B.VAL_END)], D[D.period > B.VAL_END]
    m = lgb.train(P, lgb.Dataset(tr[B.FEATURES], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[B.FEATURES], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict(te[B.FEATURES], num_iteration=m.best_iteration).argmax(1)
    maj = tr.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax())
    pm = te.fund.map(maj).fillna(int(tr.y.value_counts().idxmax())).to_numpy()
    pf = pd.DataFrame({"f": te.fund.to_numpy(), "m": p == te.y.to_numpy(), "b": pm == te.y.to_numpy()}).groupby("f").mean()
    d = (pf.m - pf.b).to_numpy() * 100; rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    rows.append({"variant": name, "test_rows": len(te), "dropped_share_all": float(flag.mean()), "gain": d.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(B.EXP / "late_filing_check.csv", index=False)
