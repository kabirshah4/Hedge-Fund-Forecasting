"""Step 32: fine-tuned Chronos-2 and Chronos-2 embeddings (third review: RQ2 was zero-shot only).

Two ways to give the foundation model a fair chance with our training data:

  fine-tuned   Chronos-2 is fine-tuned (all weights) on every position's share
               history (with the stock's quarterly returns as a past
               covariate) ending in the training period, validated on 2021,
               then used exactly like the zero-shot model in run_chronos.py:
               score = P(up > 1%) - P(down < -1%), two cut-offs tuned on 2021.
  embeddings   Chronos-2's encoder summarizes each position's share history up
               to t-1 (mean over patches, then 16 principal components fitted on
               training rows). These 16 numbers are added to the LightGBM
               features, and LightGBM is trained on the full training window,
               for both the zero-shot and the fine-tuned encoder.

Threshold-free metric for the forecasters: AUC of the score for BUY vs SELL.

Output: experiments/rq2_fm_finetune.csv
Usage:  .venv/bin/python src/fm_finetune.py [--steps 2000]
"""

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import baselines as BS
import build_features as BF
import robustness as RB
import run_chronos as RC

ROOT = RC.ROOT
PROC, EXP = RC.PROC, RC.EXP
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def q_of(ts: pd.Timestamp) -> int:
    return int(BF.qn(pd.Series([ts])).iloc[0])


def training_series(H: pd.DataFrame, cov: pd.DataFrame, last_q: int) -> list[dict]:
    """Every continuous holding run, cut at last_q, with >= 3 quarters."""
    Hc = H[H["q"] <= last_q].merge(cov, on=["cusip", "q"], how="left").sort_values(["fund", "cusip", "q"])
    out = []
    for _, g in Hc.groupby(["fund", "cusip", "run"], sort=False):
        if len(g) < 3:
            continue
        x = g["x"].to_numpy(np.float32)[-RC.CONTEXT - 1:]
        r = np.nan_to_num(g["ret"].to_numpy(np.float32)[-RC.CONTEXT - 1:])
        out.append({"target": x / x[-1], "past_covariates": {"ret": r}})
    return out


def forecast(pipe, inputs, rows, keep) -> pd.DataFrame:
    qs, _ = pipe.predict_quantiles(inputs, prediction_length=1, quantile_levels=list(RC.QLEVELS), batch_size=512)
    qmat = torch.stack([q[0, 0, :] for q in qs]).float().numpy()
    sub = rows.iloc[keep].copy()
    sub["score"] = (qmat > 1.01).mean(1) - (qmat < 0.99).mean(1)
    return sub


def evaluate(sub: pd.DataFrame, name: str) -> dict:
    val = sub[sub["period"] <= RC.VAL_END]
    test = sub[sub["period"] > RC.VAL_END]
    lo, hi = RC.tune(val["score"].to_numpy(), val["y"].to_numpy())
    pred = RC.score_to_label(test["score"].to_numpy(), lo, hi)
    y = test["y"].to_numpy()
    bs = test["y"] != 1
    return {"model": name, "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "mean_fund_accuracy": pd.Series(pred == y).groupby(test["fund"].to_numpy()).mean().mean(),
            "auc_buy_vs_sell": roc_auc_score(test.loc[bs, "y"] == 2, test.loc[bs, "score"]),
            "test_rows": len(test)}


def embed(pipe, inputs: list, bs: int = 1024) -> np.ndarray:
    targets = [i["target"] if isinstance(i, dict) else i for i in inputs]
    out = []
    for s in range(0, len(targets), bs):
        emb, _ = pipe.embed([torch.tensor(t) for t in targets[s:s + bs]], batch_size=bs)
        out.append(torch.stack([e[0].float().mean(0) for e in emb]).cpu().numpy())
    return np.concatenate(out)


def lgb_with(T: pd.DataFrame, extra: list[str]) -> dict:
    tr, va, te = RB.train_split(T)
    feats = BS.FEATURES + extra
    m, it = RB.fit(tr, va, feats, RB.PARAMS)
    proba = m.predict(te[feats], num_iteration=it)
    p = proba.argmax(1)
    y = te["y"].to_numpy()
    maj = RB.majority_pred(tr, te)
    pf = pd.DataFrame({"f": te["fund"].to_numpy(), "m": p == y, "b": maj == y}).groupby("f").mean()
    bs = y != 1
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "mean_fund_accuracy": pf["m"].mean(), "gain_points": (pf["m"] - pf["b"]).mean() * 100,
            "auc_buy_vs_sell": roc_auc_score(y[bs] == 2, proba[bs, 2] - proba[bs, 0]), "test_rows": len(te)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    T = pd.read_parquet(PROC / "features.parquet").reset_index(drop=True)
    H = RC.share_history()
    cov = RC.covariate_table(["B"])[["cusip", "q", "ret"]]
    rows_eval = T[T["period"] > RC.TRAIN_END][["fund", "cusip", "q", "period", "y"]].reset_index(drop=True)
    inputs_eval, keep_eval = RC.build_inputs(rows_eval, H, cov, ["ret"])
    results = []

    zs = Chronos2Pipeline.from_pretrained(RC.MODEL, device_map=DEVICE)
    t0 = time.time()
    results.append({**evaluate(forecast(zs, inputs_eval, rows_eval, keep_eval), "Chronos-2 zero-shot (own + returns)"),
                    "minutes": (time.time() - t0) / 60})
    print(results[-1], flush=True)

    tq, vq = q_of(RC.TRAIN_END), q_of(RC.VAL_END)
    train_s = training_series(H, cov, tq)
    val_s = training_series(H, cov, vq)
    rng = np.random.default_rng(3)
    val_s = [val_s[i] for i in rng.choice(len(val_s), min(5000, len(val_s)), replace=False)]
    print(f"fine-tuning on {len(train_s):,} series, {args.steps} steps, device {DEVICE}", flush=True)
    t0 = time.time()
    ft = zs.fit(train_s, prediction_length=1, validation_inputs=val_s, finetune_mode="full",
                context_length=RC.CONTEXT, learning_rate=1e-5, num_steps=args.steps, batch_size=256,
                output_dir=str(PROC / "chronos2_ft"))
    ft_min = (time.time() - t0) / 60
    results.append({**evaluate(forecast(ft, inputs_eval, rows_eval, keep_eval), "Chronos-2 fine-tuned (own + returns)"),
                    "minutes": ft_min})
    print(results[-1], flush=True)

    # embeddings into LightGBM, on every row (train, validation, test)
    allrows = T[["fund", "cusip", "q", "period", "y"]]
    inputs_all, keep_all = RC.build_inputs(allrows, H, cov, [])
    tr_mask = (T["period"].to_numpy()[keep_all] <= RC.TRAIN_END)
    base = lgb_with(T, [])
    results.append({"model": "LightGBM (main features)", **base})
    print(results[-1], flush=True)
    for tag, pipe in [("zero-shot", zs), ("fine-tuned", ft)]:
        E = embed(pipe, inputs_all)
        pca = PCA(16, random_state=0).fit(E[tr_mask])
        Z = np.full((len(T), 16), np.nan, dtype=np.float32)
        Z[keep_all] = pca.transform(E)
        names = [f"emb{i}" for i in range(16)]
        T2 = pd.concat([T, pd.DataFrame(Z, columns=names)], axis=1)
        r = lgb_with(T2, names)
        r["gain_vs_main_lightgbm"] = r["gain_points"] - base["gain_points"]
        results.append({"model": f"LightGBM + Chronos-2 embeddings ({tag})", **r})
        print(results[-1], flush=True)

    R = pd.DataFrame(results)
    R.to_csv(EXP / "rq2_fm_finetune.csv", index=False)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
