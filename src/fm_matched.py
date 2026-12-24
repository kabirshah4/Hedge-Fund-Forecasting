"""Pre-specified (STATUS.md 2026-12-24, R18b): Chronos-2 classifier vs LightGBM given only past actions and fund identity,
same fund-quarters, paired fund bootstrap. Writes experiments/fm_matched.csv."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
src = open(Path(__file__).with_name("ladder.py")).read()
exec(src[:src.find("lad, rk, prs, store = [], [], [], {}")])
rows = []
for name, smp, files in [("Form ADV", "adv", ["experiments_adv/rq2_fm_e2e_preds.parquet"]), ("hand-picked", "main", [f"experiments/rq2_fm_e2e_pre2{s}_preds.parquet" for s in ("", "_s1", "_s2")])]:
    T, _ = prep(smp); tr, va, te = T[T.period <= "2020-12-31"], T[(T.period > "2020-12-31") & (T.period <= "2021-12-31")], T[T.period > "2021-12-31"].copy()
    te["ok"] = fit(tr, va, te, LADDER["H"]).argmax(1) == te.y
    Cs = [pd.read_parquet(ROOT / f) for f in files]; te = te.merge(Cs[0][["fund", "q"]].drop_duplicates(), on=["fund", "q"])
    c = pd.concat([(C.pred == C.y).groupby(C.fund).mean() for C in Cs], axis=1).mean(axis=1) * 100
    d = (te.ok.groupby(te.fund).mean() * 100 - c).dropna().to_numpy(); r = np.random.default_rng(0)
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    rows.append({"sample": name, "lgbmH_minus_chronos": d.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "funds": len(d), "rows_lgbm": len(te), "rows_chronos": len(Cs[0]), "chronos_seeds": len(Cs)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "fm_matched.csv", index=False); print(R.round(2).to_string(index=False))
