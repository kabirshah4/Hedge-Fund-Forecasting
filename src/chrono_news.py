"""News through a language model that cannot have seen the test period.

Llama 3.1 and FinBERT were trained on text that overlaps our 2022-2023 test
news, so a news effect could reflect memorized outcomes. ChronoBERT (He, Lv,
Manela and Wu, 2025) is pretrained only on text dated up to a cut-off; we use
the 2020-12-31 version (manelalab/chrono-bert-v1-20201231), whose cut-off
precedes both the validation year and the test period.

Steps
  1. Embed every headline (mean-pooled last hidden state, max 64 tokens),
     after removing headlines that report a stake or filing (rq2_models.STAKE).
  2. Average embeddings per (stock, quarter); cache to
     data/processed/chrono_news_emb.parquet.
  3. PCA(16) fit on training quarters only; add the 16 components for quarter
     t-1 (forecast) or quarter t (nowcast) to the main LightGBM features.
  4. Score on the 2022-2023 news window exactly as rq2_models.py does
     (per-fund accuracy gain over the main model, fund bootstrap CI).

Output: experiments/rq2_chrono_news.csv
Usage:  .venv/bin/python src/chrono_news.py
"""

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from transformers import AutoModel, AutoTokenizer

import baselines as BS
import rq2_models as R2

PROC, EXP = R2.PROC, R2.EXP
MODEL = "manelalab/chrono-bert-v1-20201231"
CACHE = PROC / "chrono_news_emb.parquet"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
K = 16


def embed_all() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    N = pd.read_parquet(PROC / "news_headlines.parquet", columns=["cusip", "quarter", "headline"])
    N = N[~N["headline"].str.contains(R2.STAKE, case=False, regex=True)].reset_index(drop=True)
    print(f"embedding {len(N):,} headlines with {MODEL} on {DEVICE}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(DEVICE).eval()
    texts = N["headline"].astype(str).tolist()
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    bs = 512
    with torch.no_grad():
        for s in range(0, len(texts), bs):
            b = tok(texts[s:s + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEVICE)
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            out[s:s + bs] = ((h * m).sum(1) / m.sum(1)).float().cpu().numpy()
            if (s // bs) % 200 == 0:
                print(f"  {s:,}/{len(texts):,}", flush=True)
    E = pd.DataFrame(out.astype(np.float32))
    E["cusip"], E["q"] = N["cusip"].to_numpy(), N["quarter"].astype(int).to_numpy()
    A = E.groupby(["cusip", "q"]).mean().reset_index()
    A.columns = [str(c) for c in A.columns]
    A.to_parquet(CACHE, index=False)
    return A


def main() -> None:
    A = embed_all()
    T = pd.read_parquet(PROC / "features.parquet")
    dims = [c for c in A.columns if c not in ("cusip", "q")]
    train_q = T.loc[T["period"] <= BS.TRAIN_END, "q"].max()
    pca = PCA(K, random_state=0).fit(A.loc[A["q"] <= train_q, dims].to_numpy())
    Z = pd.DataFrame(pca.transform(A[dims].to_numpy()), columns=[f"cb{i}" for i in range(K)])
    Z["cusip"], Z["q"] = A["cusip"].to_numpy(), A["q"].to_numpy()
    prev = Z.rename(columns={f"cb{i}": f"cb{i}_prev" for i in range(K)}).assign(q=Z["q"] + 1)
    now = Z.rename(columns={f"cb{i}": f"cb{i}_now" for i in range(K)})
    T = T.merge(prev, on=["cusip", "q"], how="left").merge(now, on=["cusip", "q"], how="left")
    sets = {"base": BS.FEATURES,
            "+chronobert_prev": BS.FEATURES + [f"cb{i}_prev" for i in range(K)],
            "+chronobert_now": BS.FEATURES + [f"cb{i}_now" for i in range(K)]}
    train = T[T["period"] <= BS.TRAIN_END]
    val = T[(T["period"] > BS.TRAIN_END) & (T["period"] <= BS.VAL_END)]
    test = T[(T["period"] > BS.VAL_END) & (T["period"] <= R2.NEWS_END)]
    print(f"news-window test rows {len(test):,}; with ChronoBERT news now: {test['cb0_now'].notna().mean():.0%}")
    preds = {n: R2.fit_predict(train, val, test, f) for n, f in sets.items()}
    rows = []
    for n, p in preds.items():
        lo, hi = R2.boot_ci(test, p, preds["base"]) if n != "base" else (np.nan, np.nan)
        rows.append({"window": "2022-2023 (news window)", "model": n, "accuracy": accuracy_score(test["y"], p),
                     "mean_fund_accuracy": R2.per_fund_acc(test, p).mean(),
                     "gain_vs_base_points": (R2.per_fund_acc(test, p).mean() - R2.per_fund_acc(test, preds["base"]).mean()) * 100,
                     "ci95_low": lo, "ci95_high": hi, "pca_var_explained": pca.explained_variance_ratio_.sum()})
    R = pd.DataFrame(rows)
    R.to_csv(EXP / "rq2_chrono_news.csv", index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
