"""Pre-specified (STATUS.md 2026-12-17, item 2): is manager heterogeneity in predictability stable and
explained by the training-period concentration trait?
For each sample: per-fund LightGBM gain over the fund majority in test halves H1 (2022Q1-2024Q1) and
H2 (2024Q2-2026Q2); Spearman(H1, H2); gain gap low- minus high-concentration funds (training majority share
<= 0.5, as in the paper) in each half; OLS of full-test gain on the trait plus rival controls (training
activity = share of non-HOLD labels, log median holdings, log training rows). Fund-bootstrap 95% CIs (2000).
Writes experiments/heterogeneity.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
TRAIN_END, SPLIT = pd.Timestamp("2020-12-31"), pd.Timestamp("2024-03-31")
SAMPLES = [("hand-picked", ""), ("Form ADV", "_adv"), ("Form ADV incl. late filings", "_advlate"), ("long-only", "_longonly"), ("N-PORT", "_nport")]
rng = np.random.default_rng(0)


def boot(D, f, n=2000):
    v = [f(D.iloc[rng.integers(0, len(D), len(D))]) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


rows = []
for name, suf in SAMPLES:
    pp, fp = ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet", ROOT / "data" / f"processed{suf}" / "features.parquet"
    if not pp.exists():
        print("skip", name); continue
    P = pd.read_parquet(pp, columns=["fund", "period", "y", "pred_lightgbm", "pred_majority"])
    P["g"] = ((P.pred_lightgbm == P.y).astype(float) - (P.pred_majority == P.y).astype(float)) * 100
    P["half"] = np.where(P.period <= SPLIT, "H1", "H2")
    G = P.groupby(["fund", "half"]).g.mean().unstack()
    G["all"] = P.groupby("fund").g.mean()
    F = pd.read_parquet(fp, columns=["fund", "period", "y", "n_holdings"])
    tr = F[F.period <= TRAIN_END].groupby("fund")
    T = pd.DataFrame({"low": (tr.y.apply(lambda s: s.value_counts(normalize=True).iloc[0]) <= 0.5).astype(float),
                      "activity": tr.y.apply(lambda s: (s != 1).mean()),
                      "log_hold": np.log(tr.n_holdings.median()), "log_rows": np.log(tr.size())})
    D = G.join(T, how="inner").dropna()
    add = lambda m, v, ci: rows.append({"sample": name, "measure": m, "value": v, "lo": ci[0], "hi": ci[1], "funds": len(D)})
    rho = lambda d: spearmanr(d.H1, d.H2).statistic
    add("Spearman gain H1 vs H2", rho(D), boot(D, rho))
    for h in ["H1", "H2", "all"]:
        gap = lambda d, h=h: d.loc[d.low == 1, h].mean() - d.loc[d.low == 0, h].mean()
        add(f"low-minus-high concentration gap, {h}", gap(D), boot(D, gap))
    X = ["low", "activity", "log_hold", "log_rows"]

    def ols(d):
        A = np.column_stack([np.ones(len(d))] + [(d[c] - d[c].mean()) / (d[c].std() if c != "low" else 1) for c in X])
        return np.linalg.lstsq(A, d["all"].to_numpy(), rcond=None)[0]
    b = ols(D); bs = np.array([ols(D.iloc[rng.integers(0, len(D), len(D))]) for _ in range(2000)])
    for i, c in enumerate(X, 1):
        add(f"OLS coef {c}" + ("" if c == "low" else " (per SD)"), b[i], np.nanpercentile(bs[:, i], [2.5, 97.5]))
    add("share of funds low-concentration", D.low.mean() * 100, (np.nan, np.nan))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "experiments" / "heterogeneity.csv", index=False)
print(R.round(2).to_string(index=False))
