"""RQ2, reviewer request: Chronos-2 as a trained classifier.

(a) End-to-end: the Chronos-2 encoder and a classification head (mean-pooled
    encoder states -> linear, plus a learned fund embedding) are trained
    together with cross-entropy on BUY/HOLD/SELL. Train <= 2020; the epoch is
    chosen on 2021 accuracy; test 2022 on.
(b) Nonlinear head on frozen embeddings (MLP, fund one-hot), same split.
Per-fund accuracy gain over each fund's majority action, fund-resampled CI.
Writes experiments/rq2_fm_e2e.csv. Inputs are the same share histories
(up to t-1) as run_chronos.py / fm_probe.py.

Usage: OMP_NUM_THREADS=1 .venv/bin/python src/fm_e2e.py [--epochs 3] [--max-train 150000]
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from chronos import Chronos2Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import robustness as RB
import run_chronos as RC
from fm_finetune import DEVICE, EXP, PROC, embed
from fm_probe import gain_ci

torch.manual_seed(0)


def pad(targets: list, L: int) -> torch.Tensor:
    X = torch.full((len(targets), L), float("nan"))
    for i, t in enumerate(targets):
        t = np.asarray(t, dtype=np.float32)[-L:]
        X[i, L - len(t):] = torch.from_numpy(t)
    return X


class Head(nn.Module):
    def __init__(self, model, d: int, n_funds: int):
        super().__init__()
        self.model, self.fund = model, nn.Embedding(n_funds, 16)
        self.out = nn.Sequential(nn.Linear(d + 16, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, ctx, fund):
        enc, *_ = self.model.encode(context=ctx, group_ids=torch.arange(len(ctx), device=ctx.device))
        h = enc.last_hidden_state.mean(1)
        return self.out(torch.cat([h.float(), self.fund(fund)], 1))


def predict(net, X, F, bs=512):
    net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(net(X[s:s + bs].to(DEVICE), F[s:s + bs].to(DEVICE)).argmax(1).cpu())
    net.train()
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=150000)
    ap.add_argument("--enc-lr", type=float, default=1e-5)
    ap.add_argument("--out", default="rq2_fm_e2e.csv")
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="torch + shuffle seed (0 = original runs)")
    ap.add_argument("--random-init", action="store_true", help="same architecture, weights re-initialised (no pretraining)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    T = pd.read_parquet(PROC / "features.parquet").reset_index(drop=True)
    H = RC.share_history()
    cov = RC.covariate_table(["B"])[["cusip", "q", "ret"]]
    inputs, keep = RC.build_inputs(T[["fund", "cusip", "q", "period", "y"]], H, cov, [])
    T = T.iloc[np.where(keep)[0]].reset_index(drop=True) if keep.dtype == bool else T.iloc[keep].reset_index(drop=True)
    targets = [i["target"] if isinstance(i, dict) else i for i in inputs]
    per = T["period"]
    tr = (per <= RC.TRAIN_END).to_numpy()
    va = ((per > RC.TRAIN_END) & (per <= RC.VAL_END)).to_numpy()
    te = (per > RC.VAL_END).to_numpy()
    maj = RB.majority_pred(T[tr], T[te])
    y = T["y"].to_numpy()
    fid = pd.factorize(T["fund"])[0]
    out = []

    # (b) nonlinear head on frozen fine-tuned embeddings (as in fm_probe)
    prev = EXP / "rq2_fm_e2e.csv"
    if args.skip_mlp:
        pass
    elif prev.exists() and "MLP" in prev.read_text():
        out.append(pd.read_csv(prev).iloc[0].to_dict())
    else:
        pipe = Chronos2Pipeline.from_pretrained(str(PROC / "chronos2_ft" / "finetuned-ckpt"), device_map=DEVICE)
        E = np.hstack([embed(pipe, inputs), np.eye(fid.max() + 1, dtype=np.float32)[fid]])
        sc = StandardScaler().fit(E[tr]); Es = sc.transform(E)
        best = None
        for a in [1e-4, 1e-2]:
            m = MLPClassifier((128,), alpha=a, max_iter=50, early_stopping=True, random_state=0).fit(Es[tr], y[tr])
            acc = (m.predict(Es[va]) == y[va]).mean()
            if best is None or acc > best[0]:
                best = (acc, m)
        g, lo, hi = gain_ci(T[te], best[1].predict(Es[te]), maj)
        out.append({"variant": "MLP head on frozen fine-tuned embeddings + fund", "gain_points": g, "ci_low": lo, "ci_high": hi})
        print(out[-1], flush=True)
        del pipe, E, Es

    # (a) end-to-end from the public Chronos-2 weights
    pipe = Chronos2Pipeline.from_pretrained(RC.MODEL, device_map=DEVICE)
    model = pipe.model.float().to(DEVICE)
    if args.random_init:
        torch.manual_seed(0)
        if hasattr(model, "_init_weights"):
            model.apply(model._init_weights)
        for mod in model.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
        print("random init: pretrained weights discarded", flush=True)
    X = pad(targets, RC.CONTEXT)
    F = torch.from_numpy(fid).long()
    Y = torch.from_numpy(y).long()
    with torch.no_grad():
        d = model.encode(context=X[:2].to(DEVICE), group_ids=torch.arange(2, device=DEVICE))[0].last_hidden_state.shape[-1]
    net = Head(model, d, fid.max() + 1).to(DEVICE)
    opt = torch.optim.AdamW([{"params": net.model.parameters(), "lr": args.enc_lr},
                             {"params": list(net.fund.parameters()) + list(net.out.parameters()), "lr": 1e-3}])
    lossf = nn.CrossEntropyLoss()  # unweighted: the metric is accuracy
    itr = np.where(tr)[0]
    iva, ite = np.where(va)[0], np.where(te)[0]
    rng = np.random.default_rng(args.seed)
    best_acc, best_state = -1, None
    for ep in range(args.epochs):
        idx = rng.permutation(itr)[: args.max_train]
        for s in range(0, len(idx), 256):
            b = idx[s:s + 256]
            loss = lossf(net(X[b].to(DEVICE), F[b].to(DEVICE)), Y[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
            if (s // 256) % 100 == 0:
                print(f"epoch {ep} step {s // 256} loss {loss.item():.3f}", flush=True)
        acc = (predict(net, X[iva], F[iva]) == y[iva]).mean()
        print(f"epoch {ep} val acc {acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    pte = predict(net, X[ite], F[ite])
    pd.DataFrame({"fund": T.loc[te, "fund"].to_numpy(), "q": T.loc[te, "q"].to_numpy(), "y": y[te], "pred": pte, "maj": maj}).to_parquet(
        EXP / args.out.replace(".csv", "_preds.parquet"), index=False)
    g, lo, hi = gain_ci(T[te], pte, maj)
    out.append({"variant": "end-to-end fine-tuned encoder + classifier head + fund", "gain_points": g, "ci_low": lo, "ci_high": hi})
    print(out[-1], flush=True)
    R = pd.DataFrame(out)
    R.to_csv(EXP / args.out, index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
