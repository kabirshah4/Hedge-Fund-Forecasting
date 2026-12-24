"""Pre-specified (STATUS.md 2026-12-24, R16a): LSTM with past actions only vs the full LSTM, same network and split.
Usage: SAMPLE=adv python src/lstm_ladder.py full|H3|H8   -> <exp>/lstm_ladder_<variant>.csv (per-fund accuracy by seed)
       python src/lstm_ladder.py summary                 -> experiments/lstm_ladder.csv"""
import sys
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
var = sys.argv[1]
if var == "summary":
    from pathlib import Path
    R = Path(__file__).resolve().parent.parent; rows = []
    for smp, exp, proc in [("Form ADV", "experiments_adv", "processed_adv"), ("hand-picked", "experiments", "processed")]:
        P = pd.read_parquet(R / "data" / proc / "rq1_test_preds.parquet"); g = P.groupby("fund")
        A = pd.DataFrame({"maj": (P.pred_majority == P.y).groupby(P.fund).mean(), "lgb": (P.pred_lightgbm == P.y).groupby(P.fund).mean()}) * 100
        for v in ["full", "H3", "H8"]:
            D = pd.read_csv(R / exp / f"lstm_ladder_{v}.csv").set_index("fund"); A[v] = D.mean(axis=1) * 100
            print(smp, v, "accuracy by seed", (D.mean() * 100).round(2).to_dict())
        assert A.notna().all().all()
        g = np.random.default_rng(0); idx = g.integers(0, len(A), (5000, len(A))); V = {c: A[c].to_numpy() for c in A}
        def add(m, f):
            b = f({c: v[idx].mean(1) for c, v in V.items()}); rows.append({"sample": smp, "measure": m, "value": f({c: v.mean() for c, v in V.items()}), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5), "funds": len(A)})
        for v in ["full", "H3", "H8", "lgb"]: add(f"{v} gain", lambda a, v=v: a[v] - a["maj"])
        add("full - H3", lambda a: a["full"] - a["H3"]); add("full - H8", lambda a: a["full"] - a["H8"]); add("full - lgb", lambda a: a["full"] - a["lgb"])
        add("H3 share", lambda a: 100 * (a["H3"] - a["maj"]) / (a["full"] - a["maj"]))
    O = pd.DataFrame(rows); O.to_csv(R / "experiments" / "lstm_ladder.csv", index=False); print(O.round(2).to_string(index=False)); sys.exit()
import rq1_sequence_models as Q
T = pd.read_parquet(Q.SMP.PROC / "features.parquet").reset_index(drop=True)
X = Q.sequences(T); fid = T["fund"].astype("category").cat.codes.to_numpy(); y = T["y"].to_numpy()
tr = (T.period <= Q.BS.TRAIN_END).to_numpy(); te = (T.period > Q.BS.VAL_END).to_numpy(); va = ~tr & ~te
if var == "full":
    Ztr, fit = Q.static_matrix(T[tr]); Zva, _ = Q.static_matrix(T[va], fit); Zte, _ = Q.static_matrix(T[te], fit)
else:
    X = X.copy(); X[:, :, 4:] = 0
    if var == "H3": X[:, :-3, :] = 0
    Ztr, Zva, Zte = [np.zeros((m.sum(), 0), np.float32) for m in (tr, va, te)]
out = {}
for s in (7, 8, 9):
    torch.manual_seed(s); np.random.seed(s)
    net = Q.train_lstm(X[tr], Ztr, fid[tr], y[tr], val=(X[va], Zva, fid[va], y[va]), n_funds=int(fid.max()) + 1)
    out[s] = (Q.predict(net, X[te], Zte, fid[te]) == y[te]); print(var, s, pd.Series(out[s]).groupby(T.fund[te].to_numpy()).mean().mean(), flush=True)
D = pd.DataFrame(out).groupby(T.fund[te].to_numpy()).mean(); D.index.name = "fund"; D.to_csv(Q.SMP.EXP / f"lstm_ladder_{var}.csv")
