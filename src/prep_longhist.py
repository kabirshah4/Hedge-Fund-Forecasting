"""Join pre-2013 (text filings) and 2013-on (structured data sets) 13F data.

Shared files -> data/processed_longhist/
  implied_prices.parquet  legacy_implied_prices (periods up to 2013-03-31)
                          + implied_prices (2013-06-30 on)
  prices_daily.parquet    prices_daily_pre (2003-10 to 2012) + prices_daily
  splits.parquet          splits_pre + splits (deduplicated)
Per sample -> data/processed_{long, adv_long, longonly_long}/holdings.parquet
                          holdings_legacy (<= 2013-03-31) + holdings (>= 2013-06-30)

The switch-over is at 2013Q2, the first quarter the structured data sets
cover in full. Run after legacy_13f.py (each sample) and legacy_13f_all.py.

Usage: .venv/bin/python src/prep_longhist.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
OUT = D / "processed_longhist"
CUT_OLD, CUT_NEW = pd.Timestamp("2013-03-31"), pd.Timestamp("2013-06-30")


def fix_fund_units(a: pd.DataFrame, ip: pd.DataFrame, name: str) -> pd.DataFrame:
    """Per (fund, period) filing: if its implied prices are ~1000x (or 1/1000x)
    the all-filer price, rescale value; if off by another large factor, drop it."""
    a = a[a["shares"] > 0].copy()
    j = a.merge(ip[["cusip", "period", "implied_price"]], on=["cusip", "period"], how="left")
    lr = np.log10((j["value_usd"] / j["shares"]) / j["implied_price"]).replace([np.inf, -np.inf], np.nan)
    f = lr.groupby([j["fund"], j["period"]]).median()
    up, down = f.between(2.5, 3.5), f.between(-3.5, -2.5)
    bad = f.abs().between(0.7, 2.5) | (f.abs() > 3.5)
    key = pd.MultiIndex.from_frame(a[["fund", "period"]])
    a.loc[key.isin(f[up].index), "value_usd"] /= 1000.0
    a.loc[key.isin(f[down].index), "value_usd"] *= 1000.0
    a = a[~key.isin(f[bad].index)]
    print(f"{name}: unit check on {len(f)} filings: /1000 {int(up.sum())}, x1000 {int(down.sum())}, dropped {int(bad.sum())}")
    return a


def main() -> None:
    OUT.mkdir(exist_ok=True)
    old = pd.read_parquet(D / "processed" / "legacy_implied_prices.parquet")
    new = pd.read_parquet(D / "processed" / "implied_prices.parquet")
    ip = pd.concat([old[old["period"] <= CUT_OLD], new[new["period"] >= CUT_NEW]], ignore_index=True)
    ip.to_parquet(OUT / "implied_prices.parquet", index=False)
    print(f"implied prices: {len(ip):,} rows, {ip['period'].nunique()} periods")

    pre = D / "processed" / "prices_daily_pre.parquet"
    if pre.exists():
        p0 = pd.read_parquet(pre)
        p1 = pd.read_parquet(D / "processed" / "prices_daily.parquet")
        p0 = p0[pd.to_datetime(p0["date"]) < pd.to_datetime(p1["date"]).min()]
        P = pd.concat([p0, p1], ignore_index=True)
        P.to_parquet(OUT / "prices_daily.parquet", index=False)
        S = pd.concat([pd.read_parquet(D / "processed" / f) for f in ("splits_pre.parquet", "splits.parquet")
                       if (D / "processed" / f).exists()]).drop_duplicates(["ticker", "date"])
        S.to_parquet(OUT / "splits.parquet", index=False)
        print(f"prices: {len(P):,} rows from {P['date'].min()}; splits {len(S)}")

    for src, dst in [("processed", "processed_long"), ("processed_adv", "processed_adv_long"),
                     ("processed_longonly", "processed_longonly_long")]:
        lg = D / src / "holdings_legacy.parquet"
        if not lg.exists():
            print("missing", lg)
            continue
        a = fix_fund_units(pd.read_parquet(lg), old, dst)
        b = pd.read_parquet(D / src / "holdings.parquet")
        H = pd.concat([a[a["period"] <= CUT_OLD], b[b["period"] >= CUT_NEW]], ignore_index=True)
        (D / dst).mkdir(exist_ok=True)
        H.to_parquet(D / dst / "holdings.parquet", index=False)
        print(f"{dst}: {len(H):,} rows, {H['fund'].nunique()} funds, {H['period'].min().date()} to {H['period'].max().date()}")


if __name__ == "__main__":
    main()
