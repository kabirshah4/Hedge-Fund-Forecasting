"""R10a: three-way oracle. Predict each position's label as the fund-quarter's most common
actual label among the OTHER random half of its positions (no own label); fall back to the
training majority if that half is empty. Also re-reports the two-way (buy vs sell) rule.
Output: <experiments>/oracle3.csv.  Usage: SAMPLE=... .venv/bin/python src/oracle3.py"""
import numpy as np, pandas as pd
import robustness as RB, sample as SMP

def other_half_mode(d, seed=0):
    h = np.random.default_rng(seed).integers(0, 2, len(d))
    k = pd.DataFrame({"fund": d["fund"].to_numpy(), "q": d["q"].to_numpy(), "h": h, "y": d["y"].to_numpy()})
    c = k.groupby(["fund", "q", "h", "y"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    md = c.idxmax(axis=1).rename("mode").reset_index()
    sh = c.div(c.sum(axis=1), axis=0).reset_index()
    md["h"] = 1 - md["h"]; sh["h"] = 1 - sh["h"]
    m = k.merge(md, on=["fund", "q", "h"], how="left").merge(sh, on=["fund", "q", "h"], how="left")
    return m["mode"].to_numpy(), m[2].to_numpy(), m[0].to_numpy()

def boot(g, n=2000, seed=0):
    r = np.random.default_rng(seed); v = g.to_numpy()
    b = [v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])

def main():
    T = pd.read_parquet(SMP.PROC / "features.parquet")
    tr, va, te = RB.train_split(T)
    te = te.reset_index(drop=True)
    if "q" not in te:
        te["q"] = te["period"].dt.year * 4 + (te["period"].dt.month - 1) // 3
    y = te["y"].to_numpy(); f = te["fund"].to_numpy()
    base = RB.majority_pred(tr, te)
    mode, b, s = other_half_mode(te)
    three = np.where(np.isnan(mode.astype(float)), base, mode).astype(int)
    two = np.where(np.isnan(b), base, np.where(b >= s, 2, 0)).astype(int)
    rows = []
    bacc = pd.Series(base == y).groupby(f).mean()
    for name, p in [("oracle three-way (other-half modal label)", three), ("oracle two-way (buy vs sell)", two)]:
        g = (pd.Series(p == y).groupby(f).mean() - bacc) * 100
        lo, hi = boot(g)
        rows.append({"sample": SMP.SAMPLE, "rule": name, "gain": g.mean(), "lo": lo, "hi": hi,
                     "median_gain": g.median(), "n_funds": len(g), "share_hold_pred": float((p == 1).mean())})
    R = pd.DataFrame(rows); R.to_csv(SMP.EXP / "oracle3.csv", index=False); print(R.to_string(index=False))

if __name__ == "__main__":
    main()
