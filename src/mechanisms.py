"""Pre-specified (STATUS.md R9, E5): what kind of behavior makes trades predictable?
Implied net flow per fund-quarter f_t = (V_t - sum_s shares_{s,t-1} * p_{s,t}) / V_{t-1} (universe sleeve; contemporaneous,
so diagnostic, not a forecast input).
T1 flow regimes: gains of each ladder rung over the fund majority by |flow| tercile (within population), fund-cluster CIs.
T2 rebalancing: in the low-|flow| tercile, share of buy/sell actions that oppose the position's drift, and the mechanics
   increment G(M) - G(H) on high-|drift| positions vs. the rest.
T3 persistent preferences: own-position history increment G(H) - G(ID) in low- vs. high-flow quarters.
T4 cross-fund: per-fund full-model gain on standardized active share, flow volatility, turnover and concentration
   (training period), population fixed effects, manager-clustered SEs.
Writes experiments/mech_regimes.csv, mech_rebalance.csv, mech_crossfund.csv."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
src = open(Path(__file__).with_name("ladder.py")).read()
exec(src[:src.find("def wauc")])  # POPS, MAIN, LADDER, prep, fit, run
rng = np.random.default_rng(7)


def flows(suf):
    H = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "holdings.parquet", columns=["fund", "period", "cusip", "shares", "value_usd"])
    pp = ROOT / "data" / f"processed{suf}" / "implied_prices.parquet"
    Pr = pd.read_parquet(pp if pp.exists() else ROOT / "data" / "processed" / "implied_prices.parquet", columns=["cusip", "period", "implied_price"])
    V = H.groupby(["fund", "period"]).value_usd.sum().rename("V").reset_index()
    prev = H.assign(period=H.period + pd.offsets.QuarterEnd(1)).merge(Pr, on=["cusip", "period"], how="left")
    pas = prev.assign(pv=prev.shares * prev.implied_price).groupby(["fund", "period"]).pv.sum(min_count=1).rename("Vp").reset_index()
    F = V.merge(pas, on=["fund", "period"], how="inner")
    F = F.merge(V.assign(period=V.period + pd.offsets.QuarterEnd(1)).rename(columns={"V": "V0"}), on=["fund", "period"])
    F["flow"] = ((F.V - F.Vp) / F.V0).clip(-1, 1)
    return F[["fund", "period", "flow"]]


def cboot(v, cl, n=2000):
    g = pd.DataFrame({"v": v, "c": cl}).groupby("c").v.agg(["sum", "count"]); s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    b = [(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(g), len(g))) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


R1, R2, R4 = [], [], []
for name, smp in POPS:
    T, suf = prep(smp)
    tr_end, va_end = MAIN.get(smp, ("2020-12-31", "2021-12-31"))
    te = run(T, suf, "1900-01-01", tr_end, va_end, True)
    F = flows(suf); te = te.merge(F, on=["fund", "period"], how="left")
    te["absflow"] = te.flow.abs()
    fq = te.drop_duplicates(["fund", "period"])[["fund", "period", "absflow"]].dropna()
    fq["tercile"] = pd.qcut(fq.absflow.rank(method="first"), 3, labels=["low", "mid", "high"])
    te = te.merge(fq[["fund", "period", "tercile"]], on=["fund", "period"], how="left")
    print(name, "flow coverage", te.tercile.notna().mean().round(3), flush=True)
    for terc, D in te.dropna(subset=["tercile"]).groupby("tercile", observed=True):
        for k in ["ID", "H", "M", "X"]:
            v = (D[f"c_{k}"] - D.c_maj) * 100; lo, hi = cboot(v.values, D.fund.values)
            R1.append({"population": name, "tercile": terc, "model": k, "gain": v.mean(), "lo": lo, "hi": hi, "rows": len(D)})
        for a, b, lab in [("H", "ID", "own-position history"), ("M", "H", "mechanics"), ("X", "M", "other features")]:
            v = (D[f"c_{a}"] - D[f"c_{b}"]) * 100; lo, hi = cboot(v.values, D.fund.values)
            R1.append({"population": name, "tercile": terc, "model": lab, "gain": v.mean(), "lo": lo, "hi": hi, "rows": len(D)})
    # T2 rebalancing in low-flow quarters
    L = te[te.tercile == "low"].copy(); traded = L[L.y != 1]
    opp = ((traded.y == 0) & (traded.drift > 0)) | ((traded.y == 2) & (traded.drift < 0))
    hi_d = L.drift.abs() >= L.drift.abs().quantile(0.8)
    for lab, D in [("high |drift| (top 20%)", L[hi_d]), ("other positions", L[~hi_d])]:
        v = (D.c_M - D.c_H) * 100; lo, hi = cboot(v.values, D.fund.values)
        R2.append({"population": name, "subset": lab, "mech_increment": v.mean(), "lo": lo, "hi": hi, "rows": len(D),
                   "share_trades_against_drift": opp.mean()})
    # T4 cross-fund traits (training period)
    tr = T[T.period <= pd.Timestamp(tr_end)]
    U = pd.read_parquet(ROOT / "data" / "processed" / "universe.parquet", columns=["period", "cusip", "inst_value_usd"])
    U["uw"] = U.inst_value_usd / U.groupby("period").inst_value_usd.transform("sum")
    Hh = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "holdings.parquet", columns=["fund", "period", "cusip", "value_usd"])
    Hh = Hh[Hh.period <= pd.Timestamp(tr_end)]; Hh["w"] = Hh.value_usd / Hh.groupby(["fund", "period"]).value_usd.transform("sum")
    Hu = Hh.merge(U[["period", "cusip", "uw"]], on=["period", "cusip"], how="left").fillna({"uw": 0})
    overlap = Hu.assign(m=np.minimum(Hu.w, Hu.uw)).groupby(["fund", "period"]).m.sum()  # active share = 1 - overlap
    traits = pd.DataFrame({
        "active_share": (1 - overlap).groupby(level=0).mean(),
        "concentration": Hh.assign(w2=Hh.w ** 2).groupby(["fund", "period"]).w2.sum().groupby(level=0).mean(),
        "turnover": (tr.y != 1).groupby(tr.fund).mean(),
        "flow_vol": F[F.period <= pd.Timestamp(tr_end)].groupby("fund").flow.std()})
    g = ((te.c_X - te.c_maj) * 100).groupby(te.fund).mean().rename("gain")
    D4 = traits.join(g, how="inner").dropna(); D4["population"] = name
    R4.append(D4.reset_index().rename(columns={"index": "fund"}))
    pd.DataFrame(R1).to_csv(ROOT / "experiments" / "mech_regimes.csv", index=False)
    pd.DataFrame(R2).to_csv(ROOT / "experiments" / "mech_rebalance.csv", index=False)
    print(pd.DataFrame(R1)[lambda d: d.population == name].round(2).to_string(index=False), flush=True)

A = pd.concat(R4)
A["cik"] = A.fund.astype(str)
for c in ["active_share", "concentration", "turnover", "flow_vol"]:
    A[c + "_z"] = A.groupby("population")[c].transform(lambda x: (x - x.mean()) / x.std())
A.to_csv(ROOT / "experiments" / "mech_crossfund_data.csv", index=False)
m = smf.ols("gain ~ active_share_z + concentration_z + turnover_z + flow_vol_z + C(population)", A).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(A.population + A.cik)[0]})
out = pd.DataFrame({"coef": m.params, "lo": m.conf_int()[0], "hi": m.conf_int()[1], "p": m.pvalues}).loc[lambda d: d.index.str.endswith("_z")]
out["funds"] = len(A); out.to_csv(ROOT / "experiments" / "mech_crossfund.csv"); print(out.round(3))
