"""Pre-specified (STATUS.md 2026-12-23, R15d): Chronos-2 classifier vs LightGBM, on-time Form ADV, same fund-quarters.
Same computation as fm_seed_paired.py. Writes experiments_adv/fm_paired.csv."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; E = ROOT / "experiments_adv"
L = pd.read_parquet(ROOT / "data/processed_adv/rq1_test_preds.parquet", columns=["fund", "q", "y", "pred_lightgbm", "pred_majority"])
C = pd.read_parquet(E / "rq2_fm_e2e_preds.parquet")
L = L.merge(C[["fund", "q"]].drop_duplicates(), on=["fund", "q"])
g = lambda D, p, b: ((D[p] == D.y).groupby(D.fund).mean() - (D[b] == D.y).groupby(D.fund).mean()) * 100
cg, lg = g(C, "pred", "maj"), g(L, "pred_lightgbm", "pred_majority"); d = (lg - cg).dropna().to_numpy()
rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
R = pd.DataFrame([{"chronos_gain": cg.mean(), "lgbm_gain_same_cells": lg.mean(), "lgbm_minus_chronos": d.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "funds": len(d), "rows_chronos": len(C), "rows_lgbm": len(L)}])
R.to_csv(E / "fm_paired.csv", index=False); print(R.round(2).to_string(index=False))
