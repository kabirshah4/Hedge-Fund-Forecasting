"""Book-context model (reviewer request): LightGBM that sees each position relative to the
fund's whole book at t-1. Adds within-fund-quarter percentile ranks of position features and
fund-level book aggregates; same LightGBM settings as baselines.py. All inputs are dated t-1.
Output: <EXP>/book_context.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd
import baselines as B

T = pd.read_parquet(B.PROC / "features.parquet")
g = T.groupby(["fund", "q"])
REL = ["ret_lag1", "mom4_lag1", "size_rank", "log_weight", "peer_buy_share", "holding_age"]
for c in REL:
    T[f"{c}_rk"] = g[c].rank(pct=True)
w = np.exp(T["log_weight"])
T["book_ret"] = (w * T["ret_lag1"].fillna(0)).groupby([T["fund"], T["q"]]).transform("sum") / w.groupby([T["fund"], T["q"]]).transform("sum")
T["book_hhi"] = (w ** 2).groupby([T["fund"], T["q"]]).transform("sum")
T["rel_ret"] = T["ret_lag1"] - T["book_ret"]
EXTRA = [f"{c}_rk" for c in REL] + ["book_ret", "book_hhi", "rel_ret"]
tr, va, te = T[T.period <= B.TRAIN_END], T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)], T[T.period > B.VAL_END]
maj = tr.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax())
pm = te["fund"].map(maj).fillna(int(tr.y.value_counts().idxmax())).to_numpy()
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
rows, y, f = [], te["y"].to_numpy(), te["fund"].to_numpy()
pf_main = None
for name, F in [("main features", B.FEATURES), ("main + book context", B.FEATURES + EXTRA)]:
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict(te[F], num_iteration=m.best_iteration).argmax(1)
    pf = pd.DataFrame({"f": f, "m": p == y, "b": pm == y}).groupby("f").mean()
    d = (pf.m - pf.b).to_numpy() * 100
    rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    row = {"model": name, "fund_acc": pf.m.mean() * 100, "gain": d.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)}
    if pf_main is None:
        pf_main = pf.m
    else:
        dd = (pf.m - pf_main).to_numpy() * 100
        bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
        row.update(diff_vs_main=dd.mean(), diff_lo=np.percentile(bs, 2.5), diff_hi=np.percentile(bs, 97.5))
    rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv(B.EXP / "book_context.csv", index=False)
