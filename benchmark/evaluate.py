"""Institutional-trade prediction benchmark: one evaluation protocol for every model.

Usage:
  .venv/bin/python benchmark/evaluate.py --population adv --preds my_preds.parquet [--out report.json]
  .venv/bin/python benchmark/evaluate.py --population adv --reference      # evaluate the paper's LightGBM

Predictions: one row per test position with columns fund, cusip, period, p_sell, p_hold, p_buy.
The task, the frozen splits and the label definition live in benchmark/splits.json.

Reported (all per-fund means, so every fund counts equally):
  accuracy, gain over each fund's training majority (fund and manager-cluster bootstrap CIs),
  gain over pooled class frequencies, log-loss vs. each fund's training class frequencies,
  within-fund-quarter AUC of buys vs. sells, and persistence of per-fund gains between test halves
  with the shared training baseline AND with disjoint pre-test baselines.
Checks (any failure is printed as FAIL and sets the exit code):
  split    every prediction is dated after the validation end; no training or validation rows
  cover    predictions cover the full test set (missing rows would let a model skip hard cases)
  probs    probabilities are finite, non-negative and sum to one
  baseline the model is compared with the fund majority, not only with pooled frequencies
  persist  warns when shared-baseline persistence exceeds the disjoint-baseline estimate by > 0.1
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
SPEC = json.loads((Path(__file__).with_name("splits.json")).read_text())
B = 2000


def load(pop):
    s = SPEC["populations"][pop]
    T = pd.read_parquet(ROOT / "data" / s["dir"] / "features.parquet", columns=["fund", "cusip", "period", "y"])
    H = pd.read_parquet(ROOT / "data" / s["dir"] / "holdings.parquet", columns=["fund", "cik"]).drop_duplicates("fund")
    return T, H.set_index("fund").cik.astype(str), s


def cboot(v, cl, rng):
    g = pd.DataFrame({"v": v, "c": cl}).groupby("c").v.agg(["sum", "count"]); s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    return np.percentile([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(g), len(g))) for _ in range(B)], [2.5, 97.5]).tolist()


def evaluate(pop, P):
    rng = np.random.default_rng(7)
    T, cik, s = load(pop)
    tr_end, va_end, half = map(pd.Timestamp, (s["train_end"], s["val_end"], SPEC["test_half_end"]))
    tr, te = T[T.period <= tr_end], T[T.period > va_end]
    checks = {}
    P = P[["fund", "cusip", "period", "p_sell", "p_hold", "p_buy"]]
    checks["split"] = bool((P.period > va_end).all())
    P = P[P.period > va_end]
    D = te.merge(P, on=["fund", "cusip", "period"], how="left")
    checks["cover"] = bool(D.p_buy.notna().mean() > 0.999)
    pr = D[["p_sell", "p_hold", "p_buy"]].to_numpy()
    checks["probs"] = bool(np.isfinite(pr).all() and (pr >= 0).all() and np.allclose(pr.sum(1), 1, atol=1e-4))
    D = D.dropna(subset=["p_buy"]); y = D.y.to_numpy().astype(int); pr = D[["p_sell", "p_hold", "p_buy"]].to_numpy()
    maj = tr.groupby("fund").y.agg(lambda x: x.value_counts().idxmax())
    pooled = int(tr.y.value_counts().idxmax())
    freq = tr.groupby("fund").y.value_counts(normalize=True).unstack().reindex(columns=[0, 1, 2]).fillna(0)
    fr = freq.reindex(D.fund).fillna(1 / 3).to_numpy().clip(1e-3, 1); fr /= fr.sum(1, keepdims=True)
    D = D.assign(c=(pr.argmax(1) == y).astype(float), cm=(D.fund.map(maj).fillna(1).to_numpy() == y).astype(float),
                 cp=(y == pooled).astype(float), ll=-np.log(pr[np.arange(len(D)), y].clip(1e-6, 1)), llb=-np.log(fr[np.arange(len(D)), y]),
                 sc=pr[:, 2] - pr[:, 0])
    f = D.groupby("fund")[["c", "cm", "cp", "ll", "llb"]].mean()
    g = (f.c - f.cm) * 100; cl = g.index.map(cik).fillna("unk")
    out = {"population": pop, "funds": len(f), "rows": len(D), "accuracy": f.c.mean() * 100,
           "gain_over_fund_majority": g.mean(), "ci_fund": cboot(g.values, np.arange(len(g)), rng), "ci_manager": cboot(g.values, cl.values, rng),
           "gain_over_pooled_majority": ((f.c - f.cp) * 100).mean(), "logloss_reduction_pct": 100 * (1 - f.ll.mean() / f.llb.mean())}
    E = D[D.y != 1].assign(b=lambda x: (x.y == 2).astype(int))
    a = [roc_auc_score(x.b, x.sc) for _, x in E.groupby(["fund", "period"]) if x.b.nunique() == 2 and len(x) >= 4]
    out["within_fund_quarter_auc"] = float(np.mean(a)) if a else None
    # persistence: shared training baseline vs disjoint, equal-length pre-test windows
    q = sorted(tr.period.unique()); k = SPEC["persistence_window_quarters"].get(pop, 4); w1, w2 = q[-2 * k:-k], q[-k:]
    wm = lambda qs: tr[tr.period.isin(qs)].groupby("fund").y.agg(lambda x: x.value_counts().idxmax())
    m1, m2 = wm(w1), wm(w2); h1, h2 = D[D.period <= half], D[D.period > half]
    acc = lambda d: d.groupby("fund").c.mean()
    base = lambda d, m: (d.fund.map(m) == d.y).groupby(d.fund).mean()
    S = pd.DataFrame({"s1": acc(h1) - h1.groupby("fund").cm.mean(), "s2": acc(h2) - h2.groupby("fund").cm.mean(),
                      "d1": acc(h1) - base(h1, m1), "d2": acc(h2) - base(h2, m2)}).dropna()
    out["persistence_shared_baseline"] = spearmanr(S.s1, S.s2).statistic
    out["persistence_disjoint_baselines"] = spearmanr(S.d1, S.d2).statistic
    checks["baseline"] = True
    checks["persist"] = bool(out["persistence_shared_baseline"] - out["persistence_disjoint_baselines"] <= 0.1)
    out["checks"] = checks
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--population", required=True, choices=list(SPEC["populations"]))
    ap.add_argument("--preds"); ap.add_argument("--reference", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    path = ROOT / "data" / SPEC["populations"][a.population]["dir"] / "rq1_test_preds.parquet" if a.reference else Path(a.preds)
    r = evaluate(a.population, pd.read_parquet(path))
    for k, v in r.items():
        if k != "checks": print(f"{k:32s} {v if not isinstance(v, float) else round(v, 3)}")
    for k, ok in r["checks"].items():
        print(f"check {k:8s} {'ok' if ok else ('WARN' if k == 'persist' else 'FAIL')}")
    if a.out: Path(a.out).write_text(json.dumps(r, indent=1, default=float))
    sys.exit(0 if all(v for k, v in r["checks"].items() if k != "persist") else 1)
