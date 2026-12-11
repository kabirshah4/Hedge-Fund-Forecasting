"""Step 33: are the 13F labels partly mechanical? (third review, finance reviewer)

A 13F report covers the whole firm, so a share change can reflect investor
flows (all positions scaled together) or the reporting threshold (small
positions may be left out) rather than a decision about the stock. Two checks:

  active labels   divide each continuing position's share ratio by the fund's
                  median share ratio that quarter (its common scaling), then
                  apply the same +-1% band; new positions and full exits keep
                  their labels. This removes proportional, flow-like scaling.
  above threshold drop positions worth less than $1 million at t-1 (five times
                  the $200,000 reporting threshold), whose exits may be
                  reporting artifacts; also reports how many SELL labels and
                  full exits such positions make up.

LightGBM (same features and settings) is retrained on each label variant;
reported as mean per-fund gain over each fund's majority baseline.

Output: experiments*/label_robustness.csv
Usage:  SAMPLE=main .venv/bin/python src/label_robustness.py
"""

import numpy as np
import pandas as pd

import baselines as BS
import build_labels as BL
import robustness as RB
import sample as SMP

PROC, EXP = SMP.PROC, SMP.EXP


def _ci(g: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    return {"ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}


def run(T: pd.DataFrame, name: str) -> dict:
    tr, va, te = RB.train_split(T)
    m, it = RB.fit(tr, va, BS.FEATURES, RB.PARAMS)
    p = m.predict(te[BS.FEATURES], num_iteration=it).argmax(1)
    maj = RB.majority_pred(tr, te)
    y = te["y"].to_numpy()
    pf = pd.DataFrame({"f": te["fund"].to_numpy(), "m": p == y, "b": maj == y}).groupby("f").mean()
    return {"variant": name, "test_rows": len(te), "funds": len(pf),
            "majority": pf["b"].mean() * 100, "lightgbm": pf["m"].mean() * 100,
            "gain_points": (pf["m"] - pf["b"]).mean() * 100,
            "median_gain": (pf["m"] - pf["b"]).median() * 100,
            **_ci((pf["m"] - pf["b"]).to_numpy() * 100),
            "label_share": te["y"].map({0: "SELL", 1: "HOLD", 2: "BUY"}).value_counts(normalize=True).round(3).to_dict()}


def main():
    T = pd.read_parquet(PROC / "features.parquet").reset_index(drop=True)
    L = pd.read_parquet(PROC / "labels.parquet", columns=["fund", "cusip", "period", "change_pct", "kind"])
    T = T.merge(L, on=["fund", "cusip", "period"], how="left", validate="one_to_one")
    rows = [run(T, "main labels")]

    cont = T["kind"].eq("change")
    ratio = 1 + T["change_pct"].where(cont)
    scale = ratio.groupby([T["fund"], T["q"]]).transform("median")
    active = ratio / scale - 1
    A = T.copy()
    A.loc[cont, "y"] = np.select([active[cont] > BL.TOL, active[cont] < -BL.TOL], [2, 0], 1)
    rows.append({**run(A, "active labels (net of fund-wide scaling)"),
                 "relabelled_share": float((A["y"] != T["y"]).mean())})

    H = pd.read_parquet(PROC / "holdings.parquet", columns=["fund", "period", "cusip", "value_usd"])
    H["q"] = BL.quarter_number(H["period"]) + 1  # value at t-1, attached to the label for t
    H = H.groupby(["fund", "cusip", "q"], as_index=False)["value_usd"].sum()
    T = T.merge(H, on=["fund", "cusip", "q"], how="left")
    small = T["value_usd"].fillna(0) < 1e6
    sells = T["y"].eq(0)
    exits = T["kind"].eq("full exit")
    rows.append({**run(T[~small].reset_index(drop=True), "positions worth >= $1m at t-1"),
                 "small_share_of_rows": float(small.mean()), "small_share_of_sells": float(small[sells].mean()),
                 "small_share_of_exits": float(small[exits].mean())})
    R = pd.DataFrame(rows)
    R.to_csv(EXP / "label_robustness.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
