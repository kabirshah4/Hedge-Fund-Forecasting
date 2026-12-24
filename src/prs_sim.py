"""Pre-specified (STATUS.md 2026-12-23, R14a): does the split-half persistence estimator recover known persistence
when the baseline is a discrete training-majority class? Synthetic funds; Spearman of per-fund gains across halves.
Writes experiments/prs_sim.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent.parent
NF, NT, NW, REPS = 300, 150, 150, 500   # funds, test positions per half, positions per baseline window, replications
rows = []
for rho in [0.0, 0.3, 0.6]:
    out = {k: [] for k in ["true", "shared_long", "shared_matched", "disjoint"]}
    for r in range(REPS):
        g = np.random.default_rng(1000 * int(10 * rho) + r)
        pi = g.dirichlet([2, 0.3, 2], NF)                   # SELL, HOLD, BUY shares; SELL/BUY often close, as in the data
        top = pi.max(1)
        s = g.multivariate_normal([0, 0], [[1, rho], [rho, 1]], NF) * 0.03 + 0.03   # true model skill over the true majority
        draw = lambda n: np.array([g.multinomial(n, p) for p in pi])
        c_long = draw(2 * NW).argmax(1); w1, w2 = draw(NW).argmax(1), draw(NW).argmax(1)
        gain = {k: [] for k in ["shared_long", "shared_matched", "disjoint"]}; tru = []
        for h in (0, 1):
            cnt = draw(NT) / NT
            model = g.binomial(NT, np.clip(top + s[:, h], 0, 1)) / NT
            b = lambda c: cnt[np.arange(NF), c]
            gain["shared_long"].append(model - b(c_long)); gain["shared_matched"].append(model - b(w2))
            gain["disjoint"].append(model - b(w1 if h == 0 else w2)); tru.append(s[:, h])
        out["true"].append(spearmanr(*tru).statistic)
        for k in gain: out[k].append(spearmanr(*gain[k]).statistic)
    for k, v in out.items():
        rows.append({"true_rho": rho, "estimator": k, "mean": np.mean(v), "sd": np.std(v)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "prs_sim.csv", index=False)
print(R.pivot(index="estimator", columns="true_rho", values="mean").round(3))
