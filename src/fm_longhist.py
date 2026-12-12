"""Zero-shot foundation models on long-history positions only (reviewer request).
Positions with holding_age >= 20 quarters in the test period; cut-offs tuned on all 2021 rows.
Output: experiments/fm_longhist.csv"""
import pandas as pd
import run_chronos as RC

F = pd.read_parquet(RC.PROC / "features.parquet", columns=["fund", "cusip", "q", "period", "y", "holding_age"])
C = pd.read_parquet(RC.PROC / "chronos_preds.parquet", columns=["fund", "cusip", "q", "chronos_A_score"])
T = pd.read_parquet(RC.PROC / "timesfm_scores_all.parquet", columns=["fund", "cusip", "q", "timesfm_score"])
P = pd.read_parquet(RC.PROC / "rq1_test_preds.parquet", columns=["fund", "cusip", "q", "pred_lightgbm", "pred_majority"])
D = F.merge(C, on=["fund", "cusip", "q"], how="left").merge(T, on=["fund", "cusip", "q"], how="left")
print("holding_age quantiles (test):", D[D.period > RC.VAL_END].holding_age.describe().round(1).to_dict())
rows = []
for col, name in [("chronos_A_score", "Chronos-2 zero-shot"), ("timesfm_score", "TimesFM zero-shot")]:
    sub = D[D.period > RC.TRAIN_END].dropna(subset=[col])
    val = sub[sub.period <= RC.VAL_END]
    lo, hi = RC.tune(val[col].to_numpy(), val["y"].to_numpy())
    te = sub[(sub.period > RC.VAL_END) & (sub.holding_age >= 20)].merge(P, on=["fund", "cusip", "q"])
    te = te.assign(fm=RC.score_to_label(te[col].to_numpy(), lo, hi))
    acc = lambda p: (te[p] == te["y"]).groupby(te["fund"]).mean().mean() * 100
    rows.append({"model": name, "rows": len(te), "funds": te.fund.nunique(), "fm_acc": acc("fm"),
                 "habit_acc": acc("pred_majority"), "lgbm_acc": acc("pred_lightgbm")})
R = pd.DataFrame(rows); R["fm_minus_habit"] = R.fm_acc - R.habit_acc; R["lgbm_minus_habit"] = R.lgbm_acc - R.habit_acc
R.to_csv(RC.EXP / "fm_longhist.csv", index=False); print(R.round(2).to_string(index=False))
