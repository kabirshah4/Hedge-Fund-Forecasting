"""Pre-specified (STATUS.md 2026-12-17, X): do exits and trims differ in within-fund-quarter
predictability? Uses saved LightGBM test predictions; no retraining. Output <EXP>/exit_split.csv"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import sample as SMP

P = pd.read_parquet(SMP.PROC / "rq1_test_preds.parquet")
L = pd.read_parquet(SMP.PROC / "labels.parquet")[["fund", "cusip", "period", "kind", "shares"]]
D = P.merge(L, on=["fund", "cusip", "period"], how="left", validate="1:1")
assert D.kind.notna().all()
D["s"] = D.p_buy - D.p_sell
D["cls"] = np.select([D.y == 2, (D.y == 0) & (D.shares == 0), D.y == 0], ["buy", "exit", "trim"], "hold")

x1 = []  # (fund, auc_trim, auc_exit)
x2 = []  # (fund, auc_exit_vs_retain)
for (f, q), g in D.groupby(["fund", "q"]):
    c = g.cls.to_numpy()
    if (c == "buy").any() and (c == "trim").any() and (c == "exit").any():
        b, t, e = g.s[c == "buy"].to_numpy(), g.s[c == "trim"].to_numpy(), g.s[c == "exit"].to_numpy()
        a = lambda neg: roc_auc_score(np.r_[np.ones(len(b)), np.zeros(len(neg))], np.r_[b, neg])
        x1.append((f, a(t), a(e)))
    ex = (c == "exit")
    if ex.any() and (~ex).any():
        x2.append((f, roc_auc_score(ex.astype(int), g.p_sell)))
X1 = pd.DataFrame(x1, columns=["fund", "trim", "exit"]).groupby("fund").mean()
X2 = pd.DataFrame(x2, columns=["fund", "exit_vs_retain"]).groupby("fund").mean()
rng = np.random.default_rng(0)
def boot(df, fn, n=2000):
    v = df.to_numpy(); out = [fn(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return np.percentile(out, [2.5, 97.5])
rows = []
for name, df, fn in [("buys_vs_trims", X1, lambda v: v[:, 0].mean()), ("buys_vs_exits", X1, lambda v: v[:, 1].mean()),
                     ("exits_minus_trims", X1, lambda v: (v[:, 1] - v[:, 0]).mean()),
                     ("exit_vs_retain", X2, lambda v: v[:, 0].mean())]:
    lo, hi = boot(df, fn)
    rows.append({"measure": name, "auc": fn(df.to_numpy()), "lo": lo, "hi": hi, "funds": len(df),
                 "fund_quarters": len(x1) if df is X1 else len(x2)})
sh = D.cls.value_counts(normalize=True).rename("share")
R = pd.DataFrame(rows); R.to_csv(SMP.EXP / "exit_split.csv", index=False)
print(R.round(3).to_string(index=False)); print(sh.round(3).to_string())
