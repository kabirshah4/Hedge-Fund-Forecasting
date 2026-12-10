"""RQ2 reviewer request: Chronos-2 as a classifier. A classification head
(multinomial logistic regression, cross-entropy on BUY/HOLD/SELL) is trained on
frozen Chronos-2 encoder embeddings of each position's share history, alone and
with fund identity, for the zero-shot and the fine-tuned encoder. Train on
<= 2020, choose the regularization on 2021, test 2022-2026; per-fund accuracy
gain over each fund's majority action, fund-resampled 95% CI."""
import numpy as np, pandas as pd, torch
from chronos import Chronos2Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import robustness as RB
import run_chronos as RC
from fm_finetune import embed, DEVICE, PROC, EXP

rng = np.random.default_rng(0)


def gain_ci(te, p, maj):
    d = pd.DataFrame({"f": te["fund"].to_numpy(), "d": (p == te["y"].to_numpy()).astype(float)
                      - (maj == te["y"].to_numpy()).astype(float)}).groupby("f")["d"].mean()
    dr = [d.iloc[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return d.mean() * 100, np.percentile(dr, 2.5) * 100, np.percentile(dr, 97.5) * 100


def main():
    T = pd.read_parquet(PROC / "features.parquet").reset_index(drop=True)
    H = RC.share_history()
    cov = RC.covariate_table(["B"])[["cusip", "q", "ret"]]
    rows = T[["fund", "cusip", "q", "period", "y"]]
    inputs, keep = RC.build_inputs(rows, H, cov, [])
    T = T.iloc[np.where(keep)[0]].reset_index(drop=True) if keep.dtype == bool else T.iloc[keep].reset_index(drop=True)
    per = T["period"]
    tr, va, te = (per <= RC.TRAIN_END).to_numpy(), ((per > RC.TRAIN_END) & (per <= RC.VAL_END)).to_numpy(), (per > RC.VAL_END).to_numpy()
    maj = RB.majority_pred(T[tr], T[te])
    fund_oh = pd.get_dummies(T["fund"]).to_numpy(np.float32)
    y = T["y"].to_numpy()
    out = []
    for tag, path in [("zero-shot", RC.MODEL), ("fine-tuned", str(PROC / "chronos2_ft" / "finetuned-ckpt"))]:
        pipe = Chronos2Pipeline.from_pretrained(path, device_map=DEVICE)
        E = embed(pipe, inputs)
        print(tag, "embedded", E.shape, flush=True)
        for name, X in [("embeddings only", E), ("embeddings + fund identity", np.hstack([E, fund_oh]))]:
            sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
            best = None
            for C in [0.01, 0.1, 1.0]:
                m = LogisticRegression(C=C, max_iter=300).fit(Xs[tr], y[tr])
                acc = (m.predict(Xs[va]) == y[va]).mean()
                if best is None or acc > best[0]:
                    best = (acc, m)
            p = best[1].predict(Xs[te])
            g, lo, hi = gain_ci(T[te], p, maj)
            out.append({"encoder": tag, "head": name, "gain_points": g, "ci_low": lo, "ci_high": hi})
            print(out[-1], flush=True)
    R = pd.DataFrame(out); R.to_csv(EXP / "rq2_fm_probe.csv", index=False); print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
