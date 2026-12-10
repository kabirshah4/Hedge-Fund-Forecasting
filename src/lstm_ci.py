"""Fund-resampling CI for the pooled LSTM's gain over each fund's majority action
(same model, seed and split as rq1_sequence_models.py)."""
import numpy as np, pandas as pd
import rq1_sequence_models as S

B = 2000
rng = np.random.default_rng(0)


def main() -> None:
    T = pd.read_parquet(S.SMP.PROC / "features.parquet").reset_index(drop=True)
    X = S.sequences(T)
    fid = T["fund"].astype("category").cat.codes.to_numpy()
    y = T["y"].to_numpy()
    tr = (T["period"] <= S.BS.TRAIN_END).to_numpy()
    va = ((T["period"] > S.BS.TRAIN_END) & (T["period"] <= S.BS.VAL_END)).to_numpy()
    te = (T["period"] > S.BS.VAL_END).to_numpy()
    test = T[te].copy()
    maj = S.RB.majority_pred(T[tr], test)
    Ztr, sc = S.static_matrix(T[tr])
    Zall, _ = S.static_matrix(T, sc)
    net = S.train_lstm(X[tr], Zall[tr], fid[tr], y[tr], val=(X[va], Zall[va], fid[va], y[va]),
                       epochs=40, hidden=32, n_funds=fid.max() + 1)
    p = S.predict(net, X[te], Zall[te], fid[te])
    test["d"] = (p == test["y"]).astype(float) - (maj == test["y"]).astype(float)
    f = test.groupby("fund")["d"].mean()
    draws = [f.iloc[rng.integers(0, len(f), len(f))].mean() for _ in range(B)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    R = pd.DataFrame([{"model": "LSTM (pooled)", "gain_points": f.mean() * 100, "median_fund_gain": f.median() * 100,
                       "ci95_low": lo * 100, "ci95_high": hi * 100}])
    print(R.round(2).to_string(index=False))
    R.to_csv(S.SMP.EXP / "rq1_lstm_ci.csv", index=False)


if __name__ == "__main__":
    main()
