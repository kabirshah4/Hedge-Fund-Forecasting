"""Pre-specified (STATUS.md R9, E1): dependence-aware inference.
(1) Per-fund LightGBM gain over the fund majority, fund bootstrap vs. registrant-cluster bootstrap.
(2) Persistence (disjoint pre-test baselines and the other measures): pooled across populations with
    managers that appear in several populations counted once, and with a manager-cluster bootstrap.
Writes experiments/dependence_gain.csv and experiments/dependence_persistence.csv."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "experiments"
rng = np.random.default_rng(7)
B = 2000
POPS = [("Form ADV hedge funds", "_adv"), ("hand-picked hedge funds", ""), ("long-only managers", "_longonly"),
        ("N-PORT funds", "_nport"), ("N-PORT fund families", "_nportparent")]


def ciks(suf):
    H = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "holdings.parquet", columns=["fund", "cik"]).drop_duplicates("fund")
    return H.set_index("fund").cik.astype(str).str.lstrip("0")


def cboot(v, cl, n=B):
    """Mean of v with a bootstrap over clusters cl (whole clusters drawn with replacement)."""
    g = pd.DataFrame({"v": v, "c": cl}).groupby("c").v.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    out = []
    for _ in range(n):
        i = rng.integers(0, len(g), len(g)); out.append(s[i].sum() / c[i].sum())
    return np.percentile(out, [2.5, 97.5])


rows = []
for name, suf in POPS:
    P = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
    acc = lambda col: (P[col] == P.y).groupby(P.fund).mean() * 100
    g = (acc("pred_lightgbm") - acc("pred_majority")).dropna()
    cl = g.index.map(ciks(suf)).fillna("unk")
    fl, fh = cboot(g.values, np.arange(len(g)))
    cl_lo, cl_hi = cboot(g.values, cl.values)
    rows.append({"population": name, "funds": len(g), "clusters": cl.nunique(), "gain": g.mean(), "fund_lo": fl, "fund_hi": fh,
                 "cluster_lo": cl_lo, "cluster_hi": cl_hi, "width_ratio": (cl_hi - cl_lo) / (fh - fl)})
G = pd.DataFrame(rows); G.to_csv(E / "dependence_gain.csv", index=False); print(G.round(2).to_string(index=False), flush=True)

# persistence: pooled, deduplicated, manager clusters
A = pd.read_csv(E / "persistence_funds.csv")
A = A.rename(columns={A.columns[0]: "fund"})
A["cik"] = [ciks(dict(POPS)[p]).get(f, f"unk{f}") for p, f in zip(A.population, A.fund)]
order = [p for p, _ in POPS]
MEAS = {"a": "shared training baseline", "b": "baseline from first-half outcomes", "c": "beyond mechanics G(M)",
        "d": "disjoint pre-test baselines, forward", "e": "disjoint pre-test baselines, swapped"}


def pooled(D):
    R = D.groupby("population")[[k + s for k in MEAS for s in "12"]].rank(pct=True)
    return {k: np.corrcoef(R[k + "1"], R[k + "2"])[0, 1] for k in MEAS}


def boot(D, cluster):
    grp = {c: x for c, x in D.groupby(cluster)}; keys = list(grp)
    return [pooled(pd.concat([grp[keys[j]] for j in rng.integers(0, len(keys), len(keys))])) for _ in range(B)]


rows = []
specs = {"all funds (as published)": A,
         "families dropped (N-PORT funds already contain them)": A[A.population != "N-PORT fund families"],
         "each manager once (first population in order)": A.assign(o=A.population.map(order.index)).sort_values("o").drop_duplicates("cik")}
for lab, D in specs.items():
    pt = pooled(D)
    for cl_name, cl in [("fund", D.population + "|" + D.fund.astype(str)), ("manager", D.cik)]:
        bs = boot(D.assign(cl=cl.values), "cl")
        for k, m in MEAS.items():
            v = [b[k] for b in bs]
            rows.append({"sample": lab, "bootstrap": cl_name, "measure": m, "value": pt[k], "lo": np.percentile(v, 2.5),
                         "hi": np.percentile(v, 97.5), "funds": len(D), "managers": D.cik.nunique()})
    print(pd.DataFrame(rows[-10:]).round(2).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv(E / "dependence_persistence.csv", index=False)
