"""Ex-ante predictability (design in STATUS.md before running): does a fund's
training-period majority-action share predict its test-period LightGBM gain?
Writes experiments/exante.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0); rows = []
for name, d in [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]:
    L = pd.read_parquet(ROOT / "data" / d / "labels.parquet", columns=["fund", "period", "label", "kind"])
    L = L[(L["kind"] != "new") & (L["period"] <= "2020-12-31")]
    tr = L.groupby("fund")["label"].agg(lambda s: s.value_counts(normalize=True).iloc[0]).rename("trmaj")
    P = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    P["g"] = (P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
    F = P.groupby("fund")["g"].mean().mul(100).to_frame().join(tr, how="inner").dropna()
    lo = F["trmaj"] < 0.5
    rho = spearmanr(F["trmaj"], F["g"])[0]
    br, bd = [], []
    for _ in range(2000):
        S = F.iloc[rng.integers(0, len(F), len(F))]
        br.append(spearmanr(S["trmaj"], S["g"])[0]); l = S["trmaj"] < 0.5
        if l.any() and (~l).any(): bd.append(S.loc[l, "g"].mean() - S.loc[~l, "g"].mean())
    rows.append({"sample": name, "funds": len(F), "n_low": int(lo.sum()), "rho": rho,
                 "rho_lo": np.nanpercentile(br, 2.5), "rho_hi": np.nanpercentile(br, 97.5),
                 "gain_low": F.loc[lo, "g"].mean(), "gain_high": F.loc[~lo, "g"].mean(),
                 "diff": F.loc[lo, "g"].mean() - F.loc[~lo, "g"].mean(),
                 "diff_lo": np.percentile(bd, 2.5), "diff_hi": np.percentile(bd, 97.5)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "exante.csv", index=False)
print(R.round(2).to_string(index=False))
