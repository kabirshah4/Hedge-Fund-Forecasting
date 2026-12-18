"""Pre-specified (STATUS.md 2026-12-17, S): Chronos-2 end-to-end across seeds 0-2 (hand-picked) vs LightGBM.
Per-fund accuracy gain over the fund majority; paired fund-bootstrap CI (5000) of LightGBM minus Chronos,
both measured on the same fund-quarters (Chronos keeps positions with a usable share history).
Writes experiments/fm_seed_paired.csv."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; E = ROOT / "experiments"
L = pd.read_parquet(ROOT / "data/processed/rq1_test_preds.parquet", columns=["fund", "q", "y", "pred_lightgbm", "pred_majority"])
A0 = L.assign(c=(L.pred_lightgbm == L.y).astype(float), m=(L.pred_majority == L.y).astype(float)).groupby(["fund", "q"]); lq = pd.DataFrame({"cs": A0.c.sum(), "cn": A0.c.count(), "ms": A0.m.sum(), "mn": A0.m.count()})
rng = np.random.default_rng(0); rows = []
for s, f in [(0, "rq2_fm_e2e_pre2_preds.parquet"), (1, "rq2_fm_e2e_pre2_s1_preds.parquet"), (2, "rq2_fm_e2e_pre2_s2_preds.parquet")]:
    C = pd.read_parquet(E / f)
    cells = C[["fund", "q"]].drop_duplicates()
    cg = ((C.pred == C.y).groupby(C.fund).mean() - (C.maj == C.y).groupby(C.fund).mean()) * 100
    S = lq.reset_index().merge(cells, on=["fund", "q"])
    lg = (S.groupby("fund").cs.sum() / S.groupby("fund").cn.sum() - S.groupby("fund").ms.sum() / S.groupby("fund").mn.sum()) * 100
    d = (lg - cg).dropna().to_numpy()
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append({"seed": s, "chronos_gain": cg.mean(), "lgbm_gain_same_cells": lg.mean(), "lgbm_minus_chronos": d.mean(), "lo": lo, "hi": hi, "funds": len(d)})
R = pd.DataFrame(rows); R.to_csv(E / "fm_seed_paired.csv", index=False); print(R.round(2).to_string(index=False))
