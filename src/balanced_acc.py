"""Class-mix-free metric (reviewer request): per-fund balanced accuracy (mean
recall over the classes the fund has in test) for LightGBM and the per-fund
majority baseline; averaged over funds, fund-resampled 95% CIs.
Writes experiments/balanced_acc.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc
ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0); rows = []
for name, d in [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]:
    P = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    F = P.groupby("fund").apply(lambda g: pd.Series({"lgb": bacc(g["y"], g["pred_lightgbm"]), "maj": bacc(g["y"], g["pred_majority"])}))
    F["gain"] = F["lgb"] - F["maj"]
    bs = np.array([F.iloc[rng.integers(0, len(F), len(F))][["lgb", "gain"]].mean().values for _ in range(2000)])
    rows.append({"sample": name, "funds": len(F), "bacc_lgb": F["lgb"].mean(), "bacc_maj": F["maj"].mean(),
                 "lgb_lo": np.percentile(bs[:, 0], 2.5), "lgb_hi": np.percentile(bs[:, 0], 97.5),
                 "gain": F["gain"].mean(), "gain_lo": np.percentile(bs[:, 1], 2.5), "gain_hi": np.percentile(bs[:, 1], 97.5)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "balanced_acc.csv", index=False)
print(R.round(3).to_string(index=False))
