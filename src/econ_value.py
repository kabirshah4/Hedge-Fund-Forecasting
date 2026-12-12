"""E2 economic value (design pre-specified in STATUS.md 2026-12-11).
Each test quarter, a stock signal = mean over funds holding it of the predicted
net buying for that quarter: LightGBM uses p_buy - p_sell, habit uses the fund's
majority action (+1 buy, 0 hold, -1 sell). Long top quintile, short bottom,
equal weight. Holding window: from the day the previous quarter's 13F is public
(previous quarter end + 45 days) to the end of the trade quarter, so the signal
uses only information available at the time. Writes experiments/econ_value.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_v2 as R

ROOT = Path(__file__).resolve().parent.parent
COST = 0.0010  # one-way


def spreads(P, sig, W, cmap):
    out = []
    prev_long, prev_short = set(), set()
    for per, g in P.groupby("period"):
        s = g.groupby("cusip")[sig].mean()
        s = s[s.index.map(cmap).notna()]
        if len(s) < 50:
            continue
        q = pd.qcut(s.rank(method="first"), 5, labels=False)
        L, S = set(s[q == 4].index), set(s[q == 0].index)
        start = (pd.Timestamp(per) - pd.offsets.QuarterEnd(1)) + pd.Timedelta(days=45)
        r = R.window_returns(W, start, pd.Timestamp(per))
        rl = r.reindex([cmap[c] for c in L]).mean(); rs = r.reindex([cmap[c] for c in S]).mean()
        to = (len(L - prev_long) / max(len(L), 1) + len(S - prev_short) / max(len(S), 1)) / 2 if prev_long else 1.0
        out.append({"period": per, "gross": rl - rs, "turnover": to})
        prev_long, prev_short = L, S
    D = pd.DataFrame(out)
    D["net"] = D["gross"] - 2 * COST * D["turnover"] * 2  # both legs, in and out
    return D


def main():
    W, cmap = R.price_panel()
    R.LAST = W.apply(lambda c: c.last_valid_index())
    rows = []
    for name, d in R.SAMPLES.items():
        P = pd.read_parquet(ROOT / "data" / d / R.PREDS)
        P["s_model"] = P["p_buy"] - P["p_sell"]
        P["s_habit"] = P["pred_majority"].map({0: -1, 1: 0, 2: 1})
        A = spreads(P, "s_model", W, cmap); B = spreads(P, "s_habit", W, cmap)
        M = A.merge(B, on="period", suffixes=("_m", "_h"))
        for lab, x in [("model gross", M["gross_m"]), ("model net", M["net_m"]), ("habit gross", M["gross_h"]),
                       ("habit net", M["net_h"]), ("model minus habit (gross)", M["gross_m"] - M["gross_h"])]:
            m, t, p, n = R.nw_mean(x)
            rows.append({"sample": name, "series": lab, "mean_q": m, "t": t, "p": p, "quarters": n,
                         "turnover_m": A["turnover"].mean(), "breakeven_bps": 1e4 * A["gross"].mean() / (4 * A["turnover"].mean())})
    O = pd.DataFrame(rows)
    pm = O["series"] == "model minus habit (gross)"
    O.loc[pm, "p_holm"] = R.holm(O.loc[pm, "p"])
    O.to_csv(ROOT / "experiments" / ("econ_value_long.csv" if R.LONG else "econ_value.csv"), index=False)
    print(O.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
