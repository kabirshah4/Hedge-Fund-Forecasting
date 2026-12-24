"""Pre-specified (STATUS.md 2026-12-24, R17): LightGBM seed sensitivity of the ladder H, M, M+X.
Usage: python src/seed_ladder.py <population>|summary -> experiments/seed_ladder_<population>.csv, seed_ladder.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
import baselines as B
ROOT = Path(__file__).resolve().parent.parent
POPS = [("Form ADV hedge funds", "adv"), ("hand-picked hedge funds", "main"), ("long-only managers", "longonly"),
        ("N-PORT funds", "nport"), ("N-PORT fund families", "nportparent")]
MAIN = {"nport": ("2021-06-30", "2021-12-31"), "nportparent": ("2021-06-30", "2021-12-31")}
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
H = ["fund_id", "last", "act_lag2", "act_lag3"]
M = H + ["fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
MX = M + [f for f in B.FEATURES if f not in M]


def fit(tr, va, te, F, seed):
    m = lgb.train({**P, "seed": seed, "num_threads": 2}, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(te[F], num_iteration=m.best_iteration).argmax(1)
if sys.argv[1] == "summary":
    D = pd.concat([pd.read_csv(ROOT / "experiments" / f"seed_ladder_{s}.csv") for _, s in POPS]); D["ratio"] = 100 * D.H / D.X
    D.to_csv(ROOT / "experiments" / "seed_ladder.csv", index=False); print(D.round(2).to_string(index=False))
    A = D.groupby("population", sort=False).mean(); A["ratio_of_means"] = 100 * A.H / A.X; print(A.round(2)); print(D.groupby("seed").ratio.min()); sys.exit()
rows = []
for name, smp in [p for p in POPS if p[1] == sys.argv[1]]:
    suf = "" if smp == "main" else f"_{smp}"
    T = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "features.parquet")
    T["ret_lag1"] = T.ret_lag1.fillna(0); g = T.groupby(["fund", "q"])
    T["book_ret"] = (T.weight * T.ret_lag1).groupby([T.fund, T.q]).transform("sum") / g.weight.transform("sum")
    T["drift"] = T.ret_lag1 - T.book_ret; T["wdev"] = T.log_weight - g.log_weight.transform("mean")
    T["rel_rank"] = T.rank_in_fund / T.n_holdings
    T["last"] = T.act_lag1.fillna(-1); T["fund_id"] = pd.factorize(T.fund)[0]
    tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
    tr, va, te = T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], T[T.period > va_end].copy()
    Pp = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
    te = te.merge(Pp[["fund", "cusip", "period", "pred_majority"]], on=["fund", "cusip", "period"], validate="1:1").reset_index(drop=True)
    acc = lambda p: (p == te.y).groupby(te.fund).mean() * 100
    mj = acc(te.pred_majority)
    for seed in (7, 1, 2, 3, 4, 5):
        r = {k: (acc(fit(tr, va, te, F, seed)) - mj).mean() for k, F in [("H", H), ("M", M), ("X", MX)]}
        rows.append({"population": name, "seed": seed, **r}); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "experiments" / f"seed_ladder_{smp}.csv", index=False)
