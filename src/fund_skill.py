"""Does trade unpredictability predict fund performance? (pre-specified in
docs/decisions.md, 2026-12-10, before any long-history output existed)

UNPRED(i, y) = mean log-loss of the expanding-window model on fund i's trades
in year y minus the log-loss of i's own training class frequencies
(from rolling_long.py). Outcome: i's holdings-based return over year y+1
minus the value-weighted universe return. Primary: Fama-MacBeth slope on
standardized UNPRED with controls (log portfolio value, turnover, number of
holdings, own year-y return), Newey-West (1 lag) over years.

Quarterly stock returns: quarter-end to quarter-end from daily prices
(adjusted close) where available, else 13F implied prices (ratios within 4%
of common split factors dropped). Quarterly returns above +200% or below
-95% are treated as data errors. Each quarter the fund's quarter-end
portfolio (value weights over positions with a return) is held for the next
quarter; four quarters compound into the year.

Output: <EXP>/fund_skill.csv (primary and secondary rows), <EXP>/fund_skill_panel.csv
Usage:  SAMPLE=long .venv/bin/python src/fund_skill.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

import sample as SMP

SPLITLIKE = np.array([2, 3, 4, 1.5, 5, 10, 1 / 2, 1 / 3, 1 / 4, 2 / 3, 1 / 5, 1 / 10])
rng = np.random.default_rng(17)


def stock_quarter_returns() -> pd.DataFrame:
    """(cusip, period) -> return over the NEXT quarter."""
    IP = pd.read_parquet(SMP.PROC / "implied_prices.parquet", columns=["cusip", "period", "implied_price", "n_holders"])
    IP = IP[IP["period"].dt.is_quarter_end & (IP["n_holders"] >= 3)].sort_values(["cusip", "period"])
    nxt = IP.groupby("cusip").shift(-1)
    ratio = nxt["implied_price"] / IP["implied_price"]
    ok = (nxt["period"] - IP["period"]).dt.days.between(80, 100) & ratio.notna()
    split = np.min(np.abs(ratio.to_numpy()[:, None] / SPLITLIKE[None, :] - 1), axis=1) < 0.04
    R = IP.loc[ok & ~split, ["cusip", "period"]].assign(r_ip=(ratio - 1)[ok & ~split])

    m = pd.read_parquet(SMP.PROC / "cusip_map.parquet")
    m = m[m["listed_us"].astype(bool) & m["ticker"].notna()].drop_duplicates("cusip")
    m["yt"] = m["ticker"].str.replace("/", "-").str.replace(" ", "-")
    px = pd.read_parquet(SMP.PROC / "prices_daily.parquet", columns=["date", "ticker", "adj_close"]).dropna()
    px["date"] = pd.to_datetime(px["date"])
    W = px.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    qe = pd.date_range(W.index.min(), W.index.max(), freq="QE")
    Q = W.reindex(W.index.union(qe)).ffill().loc[qe]
    # a stock must actually trade within 10 days of each quarter-end
    last = W.apply(lambda c: c.last_valid_index())
    rq = Q.shift(-1) / Q - 1
    rq = rq.stack().rename("r_px").reset_index().rename(columns={"level_0": "period", "ticker": "yt"})
    rq = rq[rq["period"] + pd.Timedelta(days=80) <= rq["yt"].map(last)]
    rq = rq.merge(m[["cusip", "yt"]], on="yt")[["cusip", "period", "r_px"]]
    R = R.merge(rq, on=["cusip", "period"], how="outer")
    R["r"] = R["r_px"].fillna(R["r_ip"])
    # data errors (reused tickers, bad prints): a quarterly return above +200%
    # or below -95% is treated as missing
    R.loc[(R["r"] > 2.0) | (R["r"] < -0.95), "r"] = np.nan
    return R[["cusip", "period", "r"]].dropna()


def fama_macbeth(D, y, xs):
    coefs = []
    for yr, g in D.groupby("year"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < len(xs) + 5:
            continue
        b = sm.OLS(g[y], sm.add_constant(g[xs])).fit().params
        coefs.append(b.rename(yr))
    C = pd.DataFrame(coefs)
    out = {}
    for x in xs:
        s = C[x]
        nw = sm.OLS(s.to_numpy(), np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
        out[x] = (s.mean(), float(nw.tvalues[0]), float(nw.pvalues[0]), len(s))
    return out


def main() -> None:
    FY = pd.read_csv(SMP.EXP / "rolling_fund_year.csv")
    FY["unpred"] = FY["logloss"] - FY["logloss_majority"]
    H = pd.read_parquet(SMP.PROC / "holdings.parquet", columns=["fund", "period", "cusip", "value_usd"])
    H = H[H["period"].dt.is_quarter_end]
    R = stock_quarter_returns()
    U = pd.read_parquet(SMP.PROC / "universe.parquet", columns=["period", "cusip", "inst_value_usd"])
    mk = U.merge(R, on=["cusip", "period"])
    mkt = mk.groupby("period").apply(lambda g: np.average(g["r"], weights=g["inst_value_usd"])).rename("r_mkt")

    # size-momentum adjusted return (pre-specified secondary): stock's next-quarter
    # return minus the mean of its universe size x momentum quintile cell that quarter
    Rs = R.sort_values(["cusip", "period"])
    Rs["mom"] = Rs.groupby("cusip")["r"].transform(lambda s: (1 + s).shift(1).rolling(4).apply(np.prod, raw=True) - 1)
    UA = U.merge(Rs, on=["cusip", "period"]).dropna(subset=["mom"])
    UA["sz"] = UA.groupby("period")["inst_value_usd"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    UA["mq"] = UA.groupby("period")["mom"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    UA["r_adj"] = UA["r"] - UA.groupby(["period", "sz", "mq"])["r"].transform("mean")
    R = R.merge(UA[["cusip", "period", "r_adj"]], on=["cusip", "period"], how="left")

    P = H.merge(R, on=["cusip", "period"])
    fq = P.groupby(["fund", "period"]).apply(lambda g: np.average(g["r"], weights=g["value_usd"])).rename("r_fund").reset_index()
    PA = P.dropna(subset=["r_adj"])
    fa = PA.groupby(["fund", "period"]).apply(lambda g: np.average(g["r_adj"], weights=g["value_usd"])).rename("r_adj").reset_index()
    fq = fq.merge(fa, on=["fund", "period"], how="left")
    fq = fq.merge(mkt.reset_index(), on="period")
    fq["year"] = (fq["period"] + pd.offsets.QuarterEnd(1)).dt.year  # return earned during this calendar year
    fyr = fq.groupby(["fund", "year"]).agg(n_q=("r_fund", "size"),
                                            r=("r_fund", lambda s: np.prod(1 + s) - 1),
                                            rm=("r_mkt", lambda s: np.prod(1 + s) - 1),
                                            ra=("r_adj", lambda s: np.prod(1 + s) - 1 if s.notna().all() else np.nan)).reset_index()
    fyr = fyr[fyr["n_q"] == 4]
    fyr["xret"] = (fyr["r"] - fyr["rm"]) * 100
    fyr["xret_adj"] = fyr["ra"] * 100

    pv = H.groupby(["fund", "period"]).agg(value=("value_usd", "sum"), n=("cusip", "size")).reset_index()
    pv["year"] = pv["period"].dt.year
    ctl = pv.sort_values("period").groupby(["fund", "year"]).last().reset_index()[["fund", "year", "value", "n"]]
    L = pd.read_parquet(SMP.PROC / "labels.parquet", columns=["fund", "period", "label"])
    L["year"] = L["period"].dt.year
    turn = L.groupby(["fund", "year"])["label"].apply(lambda s: (s != "HOLD").mean()).rename("turnover").reset_index()

    D = FY.merge(ctl, on=["fund", "year"]).merge(turn, on=["fund", "year"], how="left")
    D = D.merge(fyr[["fund", "year", "xret"]].rename(columns={"xret": "xret_now"}), on=["fund", "year"], how="left")
    nxt = fyr[["fund", "year", "xret", "xret_adj"]].assign(year=lambda d: d["year"] - 1).rename(
        columns={"xret": "xret_next", "xret_adj": "xret_adj_next"})
    D = D.merge(nxt, on=["fund", "year"], how="inner")
    D["log_value"] = np.log(D["value"])
    D["log_n"] = np.log(D["n"])
    for c in ["unpred", "log_value", "turnover", "log_n", "xret_now"]:
        D[c + "_z"] = D.groupby("year")[c].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    D.to_csv(SMP.EXP / "fund_skill_panel.csv", index=False)

    rows = []
    xs = ["unpred_z", "log_value_z", "turnover_z", "log_n_z", "xret_now_z"]
    fm = fama_macbeth(D, "xret_next", xs)
    mu, t, p, n = fm["unpred_z"]
    rows.append({"test": "primary: FM slope on UNPRED (controls)", "estimate": mu, "t": t, "p": p, "years": n, "fund_years": len(D)})
    mu, t, p, n = fama_macbeth(D, "xret_next", ["unpred_z"])["unpred_z"]
    rows.append({"test": "FM slope on UNPRED (no controls)", "estimate": mu, "t": t, "p": p, "years": n, "fund_years": len(D)})
    sp = []
    for yr, g in D.groupby("year"):
        k = pd.qcut(g["unpred"].rank(method="first"), 3, labels=False)
        sp.append(g[k == 2]["xret_next"].mean() - g[k == 0]["xret_next"].mean())
    s = pd.Series(sp)
    nw = sm.OLS(s.to_numpy(), np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    rows.append({"test": "top minus bottom tercile (pct points)", "estimate": s.mean(), "t": float(nw.tvalues[0]),
                 "p": float(nw.pvalues[0]), "years": len(s), "fund_years": len(D)})
    sp = []
    for yr, g in D.dropna(subset=["xret_adj_next"]).groupby("year"):
        k = pd.qcut(g["unpred"].rank(method="first"), 3, labels=False)
        sp.append(g[k == 2]["xret_adj_next"].mean() - g[k == 0]["xret_adj_next"].mean())
    s = pd.Series(sp)
    nw = sm.OLS(s.to_numpy(), np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    rows.append({"test": "top minus bottom tercile, size-momentum adjusted (pct points)", "estimate": s.mean(),
                 "t": float(nw.tvalues[0]), "p": float(nw.pvalues[0]), "years": len(s), "fund_years": len(D)})
    rho = D.groupby("year").apply(lambda g: g["unpred"].corr(g["xret_next"], method="spearman"))
    rows.append({"test": "mean yearly rank correlation", "estimate": rho.mean(), "t": rho.mean() / rho.std(ddof=1) * np.sqrt(len(rho)),
                 "p": np.nan, "years": len(rho), "fund_years": len(D)})
    pers = D.groupby("year").apply(lambda g: g["unpred"].corr(g.groupby("fund")["unpred"].transform("mean"), method="spearman"))
    O = pd.DataFrame(rows)
    O.to_csv(SMP.EXP / "fund_skill.csv", index=False)
    print(O.round(3).to_string(index=False))
    print(f"fund-years {len(D)}, funds {D['fund'].nunique()}, years {D['year'].min()}-{D['year'].max()}")


if __name__ == "__main__":
    main()
