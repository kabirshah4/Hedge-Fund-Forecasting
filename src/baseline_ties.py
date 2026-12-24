"""Post hoc (STATUS.md R19): how much of each population's gain rests on funds whose training-majority baseline is close to a tie.
Usage: python src/baseline_ties.py <population>|summary -> experiments/baseline_ties_<population>.csv, baseline_ties.csv"""
import sys
from pathlib import Path
_s = open(Path(__file__).with_name("audit_checks.py")).read(); exec(_s[:_s.index("te = models(T,")].replace("audit_checks_{s}", "baseline_ties_{s}").replace('"audit_checks.csv"', '"baseline_ties.csv"'))
te = models(T, {"H": H, "X": X}); tr = T[T.period <= tr_end]
sh = tr.groupby("fund").y.apply(lambda s: s.value_counts(normalize=True).reindex([0, 1, 2]).fillna(0).sort_values(ascending=False).to_numpy())
gap = sh.map(lambda v: 100 * (v[0] - v[1])); near = set(gap[gap < 5].index) & set(te.fund)
report("all", te); report("no near-tied baselines (<5 points)", te[~te.fund.isin(near)])
report("no event rows in test, same models", te[~te.event])
D = 100 * te.groupby("fund")[["maj", "H", "X"]].mean(); g = (D.X - D.maj); top = g.idxmax(); print(name, "largest gain", top, round(g[top], 1), "median gain", round(g.median(), 2), "near-tied", len(near), sorted(near)[:8])
report("without the fund with the largest gain", te[te.fund != top])
nt = T[~T.event]; b = models(nt, {"H": H, "X": X}); b["maj"] = te.maj.reindex(b.index); assert b.maj.notna().all()
report("no events, baseline from all training rows", b)
for k in ("H", "X"): rows.append({"population": name, "check": "median fund", "measure": k, "value": (D[k] - D.maj).median(), "funds": len(D)})
rows.append({"population": name, "check": "near-tied funds", "measure": "n", "value": len(near), "funds": len(D)})
pd.DataFrame(rows).to_csv(ROOT / "experiments" / f"baseline_ties_{smp}.csv", index=False)
