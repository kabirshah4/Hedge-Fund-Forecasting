"""W3 (reviewer): does training-period class concentration predict normalized improvement, not just raw
gain (which has mechanical room-to-improve)? Per fund: error reduction = (acc_model - acc_habit)/(1 - acc_habit),
log-loss improvement vs per-fund training class frequencies. OLS on training max-class share, controlling for
baseline accuracy is NOT used (it is mechanically coupled); controls: training class entropy, log positions,
training history (quarters). HC3 SEs. Output: <EXP>/concentration_test.csv"""
import numpy as np, pandas as pd, statsmodels.api as sm
import baselines as B
T = pd.read_parquet(B.PROC / "features.parquet", columns=["fund", "q", "period", "y"])
P = pd.read_parquet(B.PROC / "rq1_test_preds.parquet")
tr = T[T.period <= B.TRAIN_END]
fr = tr.groupby("fund")["y"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
X = pd.DataFrame({"maxshare": fr.max(1), "entropy": -(fr * np.log(fr.clip(1e-9))).sum(1),
                  "hist_q": tr.groupby("fund")["q"].nunique()})
pp = P[["p_sell", "p_hold", "p_buy"]].to_numpy(); y = P["y"].to_numpy()
fb = (fr.reindex(P.fund).to_numpy() + 1e-3); fb = fb / fb.sum(1, keepdims=True)
P["ll_m"] = -np.log(np.clip(pp[np.arange(len(y)), y], 1e-9, 1)); P["ll_b"] = -np.log(fb[np.arange(len(y)), y])
P["hm"] = P.pred_lightgbm == P.y; P["hb"] = P.pred_majority == P.y
G = P.groupby("fund").agg(am=("hm", "mean"), ab=("hb", "mean"), llm=("ll_m", "mean"), llb=("ll_b", "mean"), n=("y", "size"))
G["err_red"] = 100 * (G.am - G.ab) / (1 - G.ab); G["ll_imp"] = 100 * (1 - G.llm / G.llb); G["logn"] = np.log(G.n)
D = G.join(X, how="inner").dropna()
rows = []
for dep in ["err_red", "ll_imp"]:
    for ctrl in [[], ["entropy", "logn", "hist_q"]]:
        cols = ["maxshare"] + ctrl
        m = sm.OLS(D[dep], sm.add_constant(D[cols])).fit(cov_type="HC3")
        rows.append({"dep": dep, "controls": "+".join(ctrl) or "none", "coef_per_10pp": m.params["maxshare"] / 10,
                     "lo": m.conf_int().loc["maxshare", 0] / 10, "hi": m.conf_int().loc["maxshare", 1] / 10,
                     "p": m.pvalues["maxshare"], "funds": len(D)})
R = pd.DataFrame(rows); R.to_csv(B.EXP / "concentration_test.csv", index=False); print(R.round(3).to_string(index=False))
