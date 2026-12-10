"""Lookup-table baselines: each fund's most common training action given a
small key (last action; last action x holding-age bucket), falling back to the
fund's majority. Mean per-fund accuracy gain over the per-fund majority."""
import numpy as np, pandas as pd
import baselines as BS, robustness as RB, sample as SMP


def main() -> None:
    T = pd.read_parquet(SMP.PROC / "features.parquet")
    T["age_b"] = pd.cut(T["holding_age"], [-1, 2, 4, 8, 1e9], labels=False)
    T["last"] = T["act_lag1"].fillna(-9)
    tr, te = T[T["period"] <= BS.TRAIN_END], T[T["period"] > BS.VAL_END].copy()
    maj = RB.majority_pred(tr, te)
    base = RB.fund_mean_acc(te, maj)
    rows = []
    for name, key in [("fund x last action", ["fund", "last"]),
                      ("fund x last action x holding age", ["fund", "last", "age_b"])]:
        tab = tr.groupby(key)["y"].agg(lambda s: s.value_counts().idxmax()).rename("p")
        p = te.join(tab, on=key)["p"].to_numpy()
        p = np.where(np.isnan(p.astype(float)), maj, p).astype(int)
        rows.append({"model": name, "gain_points": (RB.fund_mean_acc(te, p) - base) * 100})
    # LightGBM over the (fund x last action) lookup, fund-resampled CI
    tab = tr.groupby(["fund", "last"])["y"].agg(lambda s: s.value_counts().idxmax()).rename("p")
    lk = te.join(tab, on=["fund", "last"])["p"].to_numpy()
    te["lk"] = np.where(np.isnan(lk.astype(float)), maj, lk).astype(int)
    P = pd.read_parquet(SMP.PROC / "rq1_test_preds.parquet")[["fund", "cusip", "q", "pred_lightgbm"]]
    J = te.merge(P, on=["fund", "cusip", "q"], how="inner")
    J["d"] = (J["pred_lightgbm"] == J["y"]).astype(float) - (J["lk"] == J["y"]).astype(float)
    f = J.groupby("fund")["d"].mean()
    rng = np.random.default_rng(0)
    dr = [f.iloc[rng.integers(0, len(f), len(f))].mean() for _ in range(2000)]
    lo, hi = np.percentile(dr, [2.5, 97.5])
    rows.append({"model": "LightGBM over lookup", "gain_points": f.mean() * 100, "ci_low": lo * 100, "ci_high": hi * 100,
                 "matched": len(J) / len(te)})
    R = pd.DataFrame(rows); print(R.round(2).to_string(index=False))
    R.to_csv(SMP.EXP / "lookup_baseline.csv", index=False)


if __name__ == "__main__":
    main()
