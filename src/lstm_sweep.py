"""LSTM tuning sweep (design in STATUS.md before running). Writes experiments/lstm_sweep.csv."""
import numpy as np, pandas as pd, torch, torch.nn as nn
import rq1_sequence_models as SM
import baselines as BS, robustness as RB, sample as SMP
T = pd.read_parquet(SMP.PROC / "features.parquet").reset_index(drop=True)
X = SM.sequences(T); fid = T["fund"].astype("category").cat.codes.to_numpy(); y = T["y"].to_numpy()
tr = (T["period"] <= BS.TRAIN_END).to_numpy(); va = ((T["period"] > BS.TRAIN_END) & (T["period"] <= BS.VAL_END)).to_numpy()
te = (T["period"] > BS.VAL_END).to_numpy(); test = T[te]
Ztr, sc = SM.static_matrix(T[tr]); Z, _ = SM.static_matrix(T, sc)
base = RB.fund_mean_acc(test, RB.majority_pred(T[tr], test)); rows = []
for h in (16, 32, 64, 128):
    for lr in (1e-3, 2e-3, 5e-3):
        torch.manual_seed(7)
        net = SM.train_lstm(X[tr], Z[tr], fid[tr], y[tr], val=(X[va], Z[va], fid[va], y[va]), epochs=40, hidden=h, n_funds=fid.max() + 1, lr=lr)
        with torch.no_grad():
            vl = nn.CrossEntropyLoss()(net(torch.as_tensor(X[va]), torch.as_tensor(Z[va]), torch.as_tensor(fid[va], dtype=torch.long)), torch.as_tensor(y[va], dtype=torch.long)).item()
        p = SM.predict(net, X[te], Z[te], fid[te])
        rows.append({"hidden": h, "lr": lr, "val_loss": vl, "fund_acc": RB.fund_mean_acc(test, p), "gain": (RB.fund_mean_acc(test, p) - base) * 100})
        print(rows[-1], flush=True)
R = pd.DataFrame(rows); R["chosen"] = R["val_loss"] == R["val_loss"].min()
R.to_csv(SMP.EXP / "lstm_sweep.csv", index=False); print(R.round(4).to_string(index=False))
