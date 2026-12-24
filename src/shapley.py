"""Shapley split of position-level information (pre-specified in STATUS.md 2026-12-15, item S).

Groups added on top of L1 (fund-level features): A = lagged actions, W = weight/rank/age,
S = stock characteristics. LightGBM (framework.py settings) is trained for all 8 subsets;
each group's Shapley value is its marginal log-loss reduction averaged over the 6 orderings.
Also reported as % of L0 (per-fund class frequency) log-loss and as accuracy gain over the
training fund majority. CIs: fund bootstrap on test rows, models fixed.
Usage: SAMPLE=adv python shapley.py   (unset SAMPLE = hand-picked). Output: <EXP>/shapley.csv
"""
from itertools import combinations, permutations
from math import factorial

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

import baselines as B

FUND = ["fund_id", "fund_changed", "fund_buy_share", "fund_hist_mean_action", "n_holdings", "epu_lag1"]
GROUPS = {"A": ["act_lag1", "act_lag2", "act_lag3"], "W": ["holding_age", "log_weight", "rank_in_fund"]}
GROUPS["S"] = [f for f in B.FEATURES if f not in FUND + GROUPS["A"] + GROUPS["W"]]
NAMES = {"A": "lagged actions", "W": "weight, rank, age", "S": "stock characteristics"}
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)

T = pd.read_parquet(B.PROC / "features.parquet")
tr = T[T.period <= B.TRAIN_END]; va = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
te = T[T.period > B.VAL_END]
y = te["y"].to_numpy(); f = te["fund"].to_numpy(); n = len(y)
glob = tr.y.value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).to_numpy()
ffreq = tr.groupby("fund")["y"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
PF = np.vstack([ffreq.loc[x].to_numpy() if x in ffreq.index else glob for x in f])
PF = (PF + 1e-3) / (PF + 1e-3).sum(1, keepdims=True)
hit0 = (PF.argmax(1) == y).astype(float); LL0 = -np.log(PF[np.arange(n), y])

LL, HIT, AUC = {}, {}, {}
BS = np.flatnonzero(y != 1); _cells = pd.DataFrame({"i": BS, "f": f[BS], "q": te["q"].to_numpy()[BS]}).groupby(["f", "q"]).i.apply(np.array)
_cells = {k: i for k, i in _cells.items() if len(i) >= 4 and 0 < (y[i] == 2).sum() < len(i)}  # R15e, as ladder.wauc


def fund_auc(score):
    r = {}
    for (fu, q), i in _cells.items():
        r.setdefault(fu, []).append(roc_auc_score(y[i] == 2, score[i]))
    return pd.Series({k: np.mean(v) for k, v in r.items()})


for k in range(4):
    for sub in combinations("AWS", k):
        F = FUND + sum((GROUPS[g] for g in sub), [])
        m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                      valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        pr = np.clip(m.predict(te[F], num_iteration=m.best_iteration), 1e-6, None)
        pr /= pr.sum(1, keepdims=True)
        key = frozenset(sub)
        LL[key] = -np.log(pr[np.arange(n), y]); HIT[key] = (pr.argmax(1) == y).astype(float); AUC[key] = fund_auc(pr[:, 2] - pr[:, 0])
        print("".join(sub) or "L1", round(LL[key].mean(), 4), flush=True)


def shap(D, g, size=None):  # per-row Shapley contribution: reduction of loss (D = LL) or gain in hits (D = -HIT)
    out = np.zeros(size or n)
    for perm in permutations("AWS"):
        before = frozenset(perm[:perm.index(g)])
        out += D[before] - D[before | {g}]
    return out / factorial(3)


funds = np.unique(f); fidx = pd.Series(np.arange(len(funds)), index=funds)[f].to_numpy()
rng = np.random.default_rng(0); draws = [rng.integers(0, len(funds), len(funds)) for _ in range(2000)]


def per_fund(v):
    return np.bincount(fidx, v, len(funds)) / np.bincount(fidx, None, len(funds))


def ci(pf):  # per-fund means, funds averaged (accuracy gain, as in the paper)
    return np.percentile([pf[d].mean() for d in draws], [2.5, 97.5])


CNT = np.bincount(fidx, None, len(funds))


def ci_pooled(v):  # row-pooled mean (log-loss, as in the paper), funds resampled
    S = np.bincount(fidx, v, len(funds))
    return np.percentile([S[d].sum() / CNT[d].sum() for d in draws], [2.5, 97.5])


negHIT = {k: -v for k, v in HIT.items()}
rows = []
negAUC = {k: -v.to_numpy() for k, v in AUC.items()}; na = len(next(iter(negAUC.values())))
adraws = [np.random.default_rng(1000 + b).integers(0, na, na) for b in range(2000)]
aci = lambda v: np.percentile([v[d].mean() for d in adraws], [2.5, 97.5])
for g in "AWS":
    su = shap(negAUC, g, na)
    sl = shap(LL, g); sa = shap(negHIT, g) * 100
    pl, pa = per_fund(sl), per_fund(sa)
    rows.append({"group": NAMES[g], "shap_logloss": sl.mean(), "pct_of_L0": 100 * sl.mean() / LL0.mean(), "pct_lo": 100 * ci_pooled(sl)[0] / LL0.mean(), "pct_hi": 100 * ci_pooled(sl)[1] / LL0.mean(),
                 "ll_lo": ci_pooled(sl)[0], "ll_hi": ci_pooled(sl)[1], "shap_acc_pts": pa.mean(), "acc_lo": ci(pa)[0], "acc_hi": ci(pa)[1], "shap_auc": su.mean(), "auc_lo": aci(su)[0], "auc_hi": aci(su)[1]})
full = frozenset("AWS"); base = frozenset()
tot_l = per_fund(LL[base] - LL[full]); tot_a = per_fund((HIT[full] - HIT[base]) * 100)
ta = negAUC[base] - negAUC[full]
rows.append({"group": "total (L1 -> all)", "shap_auc": ta.mean(), "auc_lo": aci(ta)[0], "auc_hi": aci(ta)[1], "shap_logloss": (LL[base] - LL[full]).mean(),
             "pct_of_L0": 100 * (LL[base] - LL[full]).mean() / LL0.mean(), "ll_lo": ci_pooled(LL[base] - LL[full])[0], "ll_hi": ci_pooled(LL[base] - LL[full])[1],
             "shap_acc_pts": tot_a.mean(), "acc_lo": ci(tot_a)[0], "acc_hi": ci(tot_a)[1]})
out = pd.DataFrame(rows); out.to_csv(B.EXP / "shapley.csv", index=False)
print(out.round(4).to_string(index=False))
