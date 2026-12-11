"""Direct test of stock selection (reviewer request): WITHIN each fund-quarter
that has both buys and sells, how well does LightGBM rank the bought positions
above the sold ones (AUC of p_buy - p_sell)? 0.5 = no better than chance at
telling which stocks the fund bought vs sold, given that it traded both ways.
Compared with the pooled AUC across all positions. Fund-quarter AUCs are
averaged per fund, then across funds; fund-resampled 95% CIs.
Writes experiments/within_auc.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)
rows = []
for name, d in [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]:
    P = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    P = P[P["y"] != 1].copy()  # buys (2) and sells (0) only
    P["s"] = P["p_buy"] - P["p_sell"]
    P["b"] = (P["y"] == 2).astype(int)
    pooled = roc_auc_score(P["b"], P["s"])
    fq = []
    for (f, q), g in P.groupby(["fund", "q"]):
        if g["b"].nunique() == 2 and len(g) >= 4:
            fq.append({"fund": f, "q": q, "auc": roc_auc_score(g["b"], g["s"]), "n": len(g)})
    FQ = pd.DataFrame(fq)
    per_fund = FQ.groupby("fund")["auc"].mean()
    bs = [per_fund.iloc[rng.integers(0, len(per_fund), len(per_fund))].mean() for _ in range(2000)]
    rows.append({"sample": name, "pooled_auc": pooled, "within_auc": per_fund.mean(),
                 "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
                 "funds": len(per_fund), "fund_quarters": len(FQ)})
    print(rows[-1], flush=True)
R = pd.DataFrame(rows)
R.to_csv(ROOT / "experiments" / "within_auc.csv", index=False)
print(R.round(3).to_string(index=False))
