"""RQ3 holdout prices (pre-specified STATUS.md 2026-12-15, item R): Yahoo adjusted closes
2026-06-01..2026-11-21 spliced onto the existing panel exactly as extend_prices.py does
(rescaled to the old value on the last common day; only later dates appended).
Writes data/processed_{mainho,advho}/prices_daily_ext.parquet; original files untouched."""
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
P = pd.read_parquet(ROOT / "data" / "processed_mainho" / "prices_daily.parquet")
P["date"] = pd.to_datetime(P["date"])
tickers = sorted(P["ticker"].unique()); new = []
for i in range(0, len(tickers), 100):
    df = yf.download(tickers[i:i + 100], start="2026-06-01", end="2026-11-22", actions=False, auto_adjust=False,
                     group_by="column", threads=True, progress=False)
    if df.empty:
        continue
    long = df.stack(level=1, future_stack=True).reset_index()
    long.columns = [str(c).lower().replace(" ", "_") for c in long.columns]
    long = long.rename(columns={long.columns[0]: "date", long.columns[1]: "ticker"}).dropna(subset=["close"])
    new.append(long[["date", "ticker", "close", "adj_close", "volume"]])
    print(f"{min(i + 100, len(tickers))}/{len(tickers)}", flush=True)
N = pd.concat(new, ignore_index=True); N["date"] = pd.to_datetime(N["date"])
last = P.groupby("ticker")["date"].max()
lastval = P.sort_values("date").groupby("ticker")["adj_close"].last()
out = []
for t, g in N.groupby("ticker"):
    if t not in last.index:
        continue
    ref = g[g["date"] == last[t]]["adj_close"]
    if ref.empty or ref.iloc[0] == 0:
        continue
    g = g[g["date"] > last[t]].copy(); g["adj_close"] *= lastval[t] / ref.iloc[0]; out.append(g)
E = pd.concat(out, ignore_index=True)
for s in ("mainho", "advho"):
    Q = pd.read_parquet(ROOT / "data" / f"processed_{s}" / "prices_daily.parquet"); Q["date"] = pd.to_datetime(Q["date"])
    pd.concat([Q, E[E.ticker.isin(Q.ticker.unique())]], ignore_index=True)[Q.columns].sort_values(["ticker", "date"]).to_parquet(
        ROOT / "data" / f"processed_{s}" / "prices_daily_ext.parquet", index=False)
print(f"appended {len(E):,} rows, {E.ticker.nunique():,} tickers, ends {E.date.max().date()}")
