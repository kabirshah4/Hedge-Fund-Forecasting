"""Calibration and precision/recall for the new-position model (reviewer request).
Same panel, features and settings as entry_model.py. Output: <EXP>/entry_calib.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd
import entry_model as EM

C = EM.panel()
tr, va = C[C.period <= EM.TRAIN_END], C[(C.period > EM.TRAIN_END) & (C.period <= EM.VAL_END)]
te = C[C.period > EM.VAL_END].copy()
P = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
m = lgb.train(P, lgb.Dataset(tr[EM.FEATS], tr.y, categorical_feature=["fund_id"]), 2000,
              valid_sets=[lgb.Dataset(va[EM.FEATS], va.y)], callbacks=[lgb.early_stopping(100, verbose=False)])
te["p"] = m.predict(te[EM.FEATS], num_iteration=m.best_iteration)
y, p = te.y.to_numpy(), te.p.to_numpy()
rows = [{"metric": "base rate", "value": y.mean()}, {"metric": "brier", "value": np.mean((p - y) ** 2)},
        {"metric": "brier, base-rate forecast", "value": np.mean((y.mean() - y) ** 2)}]
for top in [0.01, 0.05]:
    cut = np.quantile(p, 1 - top); sel = p >= cut
    rows += [{"metric": f"precision top {top:.0%}", "value": y[sel].mean()}, {"metric": f"recall top {top:.0%}", "value": y[sel].sum() / y.sum()}]
b = pd.qcut(p, 10, labels=False, duplicates="drop")
for k, g in pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b"):
    rows.append({"metric": f"decile {k} predicted/observed", "value": g.p.mean(), "observed": g.y.mean()})
R = pd.DataFrame(rows); R.to_csv(EM.EXP / "entry_calib.csv", index=False); print(R.round(4).to_string(index=False))
