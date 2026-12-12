"""BUY/SELL threshold sensitivity (reviewer request). Continuing positions are relabelled
with band tol (new positions and full exits keep labels); features unchanged; LightGBM
retrained as in label_robustness.run. Output: <EXP>/threshold_grid.csv"""
import numpy as np
import pandas as pd
import label_robustness as LR

T = pd.read_parquet(LR.PROC / "features.parquet").reset_index(drop=True)
L = pd.read_parquet(LR.PROC / "labels.parquet", columns=["fund", "cusip", "period", "change_pct", "kind"])
T = T.merge(L, on=["fund", "cusip", "period"], how="left", validate="one_to_one")
cont = T["kind"].eq("change")
rows = []
for tol in [0.005, 0.01, 0.02, 0.05, 0.10]:
    A = T.copy()
    c = A.loc[cont, "change_pct"]
    A.loc[cont, "y"] = np.select([c > tol, c < -tol], [2, 0], 1)
    r = LR.run(A, f"band {tol:.1%}"); r["tol"] = tol; rows.append(r); print(r["variant"], round(r["gain_points"], 2), r["label_share"])
pd.DataFrame(rows).to_csv(LR.EXP / "threshold_grid.csv", index=False)
