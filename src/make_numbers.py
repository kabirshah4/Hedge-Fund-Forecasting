"""Single source of truth for every number in the paper.

Reads the result files in experiments*/ and data/processed*/ and writes
  paper/numbers.tex        one LaTeX macro per number cited in the text
  paper/tables/*.tex       every results table
so the paper never contains a hand-typed result. Rerun after any experiment:
    .venv/bin/python src/make_numbers.py && (cd paper && tectonic main.tex)

Sample suffixes in macro names: M = hand-picked hedge funds (main),
A = Form ADV hedge funds, L = long-only managers.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
TAB = PAPER / "tables"
S = {"M": ("experiments", "data/processed"), "A": ("experiments_adv", "data/processed_adv"),
     "L": ("experiments_longonly", "data/processed_longonly"), "N": ("experiments_nport", "data/processed_nport"),
     "P": ("experiments_nportparent", "data/processed_nportparent")}
ALL = "MALNP"
macros: dict[str, str] = {}


def num(x, d=1, sign=False):
    """Format for LaTeX: proper minus sign, optional plus sign."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{abs(x):,.{d}f}"
    if round(x, d) < 0:
        return f"\\ensuremath{{-}}{s}"
    return ("+" if sign and round(x, d) > 0 else "") + s


def m(name, value):
    assert name.isalpha(), name
    macros[name] = value


def exp(k, f):
    return pd.read_csv(ROOT / S[k][0] / f)


def proc(k, f):
    return pd.read_parquet(ROOT / S[k][1] / f)


def sample_stats():
    rows = {}
    for k in S:
        if not (ROOT / S[k][1] / "labels.parquet").exists():
            print(f"sample_stats: no processed data for {k}; keeping its earlier macros")
            continue
        L = proc(k, "labels.parquet")
        T = proc(k, "features.parquet")
        te = T[T["period"] > "2021-12-31"]
        sh = L["label"].value_counts(normalize=True) * 100
        fq = L.groupby(["fund", "period"]).size()
        r = {"funds": L["fund"].nunique(), "active": te["fund"].nunique(), "fq": len(fq), "medpos": int(fq.median()),
             "labels": len(L), "sell": sh["SELL"], "buy": sh["BUY"], "hold": sh["HOLD"],
             "new": (L["kind"] == "new position").mean() * 100, "exit": (L["kind"] == "full exit").mean() * 100,
             "cases": len(T), "test": len(te)}
        rows[k] = r
        m(f"funds{k}", str(r["funds"]))
        m(f"active{k}", str(r["active"]))
        m(f"testrows{k}", f"{r['test']:,}")
        m(f"hold{k}", num(r["hold"]))
        m(f"new{k}", num(r["new"], 0))
    lines = [r"\begin{table}[t]",
             r"  \caption{The three samples. Labels are quarterly position changes in the 500-stock universe,",
             r"  2013Q3--2026Q2; prediction cases are positions held at the end of the previous quarter.}",
             r"  \label{tab:summary}", r"  \small", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabular}{@{}lccc@{}}", r"    \toprule",
             r"     & \multicolumn{2}{c}{Hedge funds} & Long-only \\ \cmidrule(lr){2-3}",
             r"     & Hand-picked & Form ADV & managers \\", r"    \midrule"]
    def row(label, f):
        lines.append(f"    {label} & " + " & ".join(f(rows[k]) for k in "MAL") + r" \\")
    row("Funds (active in test)", lambda r: f"{r['funds']} ({r['active']})")
    row("Fund-quarters", lambda r: f"{r['fq']:,}")
    row("Median positions", lambda r: str(r["medpos"]))
    row("Labels", lambda r: f"{r['labels']:,}")
    row(r"\quad SELL/BUY/HOLD (\%)", lambda r: f"{r['sell']:.0f}/{r['buy']:.0f}/{r['hold']:.0f}")
    row(r"\quad new/exits (\%)", lambda r: f"{r['new']:.0f}/{r['exit']:.0f}")
    row("Prediction cases", lambda r: f"{r['cases']:,}")
    row(r"\quad test (2022Q1--26Q2)", lambda r: f"{r['test']:,}")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "summary.tex").write_text("\n".join(lines) + "\n")


def rq1():
    for k in S:
        b = exp(k, "rq1_baselines.csv").set_index("model")
        m(f"base{k}", num(b.loc["majority", "mean_fund_accuracy"] * 100))
        m(f"lgb{k}", num(b.loc["lightgbm", "mean_fund_accuracy"] * 100))
        m(f"lgbpooled{k}", num(b.loc["lightgbm", "accuracy"] * 100))
        m(f"basepooled{k}", num(b.loc["majority", "accuracy"] * 100))
        bs = exp(k, "rq1_bootstrap.csv")
        f = bs[(bs["resampling"] == "by fund") & (bs["metric"] == "mean per-fund accuracy")].iloc[0]
        m(f"gain{k}", num(f["gain_points"], sign=True))
        m(f"gainlo{k}", num(f["ci95_low"]))
        m(f"gainhi{k}", num(f["ci95_high"]))
        q = bs[(bs["resampling"] == "by quarter") & (bs["metric"] == "mean per-fund accuracy")].iloc[0]
        m(f"gainqlo{k}", num(q["ci95_low"]))
        m(f"gainqhi{k}", num(q["ci95_high"]))
        x = exp(k, "rq1_metrics.csv").iloc[0]
        m(f"errred{k}", num(x["error_reduction_of_means"] * 100, 0))
        m(f"llskill{k}", num(x["logloss_skill_mean_fund"] * 100))
        m(f"aucbs{k}", f"{x['auc_buy_sell']:.2f}")
        pf = exp(k, "rq1_per_fund.csv")
        g = (pf["lightgbm"] - pf["majority"]) * 100
        m(f"medgain{k}", num(g.median()))
        m(f"nabove{k}", str(int((g > 1).sum())))
        m(f"nlowbase{k}", str(int((pf["majority"] < 0.5).sum())))
        m(f"gainlowbase{k}", num(g[pf["majority"] < 0.5].mean()))
        m(f"gainrest{k}", num(g[pf["majority"] >= 0.5].mean()))
        _r = g[pf["majority"] >= 0.5].to_numpy(); _rng = np.random.default_rng(3)
        _b = [_r[_rng.integers(0, len(_r), len(_r))].mean() for _ in range(5000)]
        m(f"gainrestlo{k}", num(np.percentile(_b, 2.5))); m(f"gainresthi{k}", num(np.percentile(_b, 97.5)))
        if not (ROOT / S[k][0] / "rq1_robustness.csv").exists():
            continue  # N-PORT samples: too few quarters for the rolling protocol
        r = exp(k, "rq1_robustness.csv")
        p = r[r["check"] == "Mimicking Finance protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
        m(f"protbase{k}", num(p["majority (per fund)"]))
        m(f"protfund{k}", num(p["LightGBM per fund"]))
        m(f"protpool{k}", num(p["LightGBM pooled"]))
        m(f"protfundgain{k}", num(p["LightGBM per fund"] - p["majority (per fund)"], sign=True))
        m(f"protpoolgain{k}", num(p["LightGBM pooled"] - p["majority (per fund)"], sign=True))
        bsr = r[r["check"] == "BUY vs SELL only"].set_index("model")
        m(f"bsbase{k}", num(bsr.loc["majority (per fund)", "mean_fund_accuracy"] * 100))
        m(f"bslgb{k}", num(bsr.loc["LightGBM", "mean_fund_accuracy"] * 100))
        m(f"bsgain{k}", num((bsr.loc["LightGBM", "mean_fund_accuracy"] - bsr.loc["majority (per fund)", "mean_fund_accuracy"]) * 100, sign=True))
        hb = r[r["check"].str.startswith("HOLD band")].set_index("model")
        m(f"hbgain{k}", num((hb.loc["LightGBM", "mean_fund_accuracy"] - hb.loc["majority (per fund)", "mean_fund_accuracy"]) * 100, sign=True))
    # main-sample model table
    b = exp("M", "rq1_baselines.csv").set_index("model")
    sq = exp("M", "rq1_sequence_models.csv")
    ms = sq[sq["check"] == "main split"].set_index("model")
    ch = exp("M", "rq2_chronos.csv").set_index("input_set")
    tf = exp("M", "rq2_tsfm_extra.csv").set_index("model")
    P = pd.read_parquet(ROOT / S["M"][1] / "rq1_test_preds.parquet")
    from sklearn.metrics import f1_score
    ex = exp("M", "rq1_extra.csv").set_index("model")
    auc = ex["auc_buy_sell"].dropna()
    from sklearn.metrics import roc_auc_score
    pb = P[P["label"] != "HOLD"]
    lg = (P["label"] != "HOLD")
    def mf(name):
        r = ms.loc[name]
        return (r["accuracy"], r["macro_f1"], r["mean_fund_accuracy"])
    rule = "rule: BUY if the fund mostly bought last quarter"
    rows = [("Majority class (per fund)", b.loc["majority", "accuracy"], b.loc["majority", "macro_f1"], b.loc["majority", "mean_fund_accuracy"], np.nan),
            ("Recent majority (8 quarters)", ex.loc["recent majority (last 8 quarters)", "accuracy"], ex.loc["recent majority (last 8 quarters)", "macro_f1"],
             ex.loc["recent majority (last 8 quarters)", "mean_fund_accuracy"], np.nan),
            ("Repeat last action", b.loc["repeat", "accuracy"], b.loc["repeat", "macro_f1"], b.loc["repeat", "mean_fund_accuracy"], np.nan),
            (r"Rule: fund's net direction at $t-1$", *mf(rule), np.nan),
            ("Logistic regression", *mf("logistic regression (pooled)"), ms.loc["logistic regression (pooled)", "auc_buy_sell"]),
            ("LSTM, 8-quarter sequences", *mf("LSTM (pooled, 8-quarter sequences)"), ms.loc["LSTM (pooled, 8-quarter sequences)", "auc_buy_sell"]),
            ("LightGBM", b.loc["lightgbm", "accuracy"], b.loc["lightgbm", "macro_f1"], b.loc["lightgbm", "mean_fund_accuracy"],
             auc["LightGBM (p_buy - p_sell)"]),
            ("Chronos-2, zero-shot", ch.loc["A", "accuracy"], ch.loc["A", "macro_f1"], ch.loc["A", "mean_fund_accuracy"], auc["Chronos-2 (raw score)"]),
            (r"\quad + returns, EPU covariates", ch.loc["D", "accuracy"], ch.loc["D", "macro_f1"], ch.loc["D", "mean_fund_accuracy"], np.nan),
            ("TimesFM 2.5, zero-shot", tf.iloc[0]["accuracy"], tf.iloc[0]["macro_f1"], tf.iloc[0]["mean_fund_accuracy"], auc["TimesFM 2.5 (raw score)"]),
            ("Chronos, finance-trained", tf.iloc[1]["accuracy"], tf.iloc[1]["macro_f1"], tf.iloc[1]["mean_fund_accuracy"],
             auc["Chronos finance-trained (raw score)"]),
            # trained end to end as a classifier: fund accuracy = majority + mean gain over 3 seeds (same cells)
            ("Chronos-2, trained classifier", np.nan, np.nan,
             b.loc["majority", "mean_fund_accuracy"] + pd.read_csv(ROOT / "experiments" / "fm_seed_paired.csv").chronos_gain.mean() / 100, np.nan)]
    ba = exp("A", "rq1_baselines.csv").set_index("model")
    sa = exp("A", "rq1_sequence_models.csv"); sa = sa[sa["check"] == "main split"].set_index("model")
    xa = exp("A", "rq1_extra.csv").set_index("model")
    adv = [ba.loc["majority", "mean_fund_accuracy"], xa.loc["recent majority (last 8 quarters)", "mean_fund_accuracy"],
           ba.loc["repeat", "mean_fund_accuracy"], sa.loc[rule, "mean_fund_accuracy"],
           sa.loc["logistic regression (pooled)", "mean_fund_accuracy"], sa.loc["LSTM (pooled, 8-quarter sequences)", "mean_fund_accuracy"],
           ba.loc["lightgbm", "mean_fund_accuracy"]] + [np.nan] * 5
    rows = [r[:4] + (adv[i],) + r[4:] for i, r in enumerate(rows)]
    best = [max(r[k] for r in rows if not np.isnan(r[k])) for k in (1, 2, 3, 4, 5)]
    lines = [r"\begin{table}[t]",
             r"  \caption{RQ1 and RQ2: predicting hedge funds' quarterly trades, test period 2022Q1--2026Q2. Columns 2--4: hand-picked sample (\testrowsM{} positions); ADV: fund accuracy for the main Form ADV sample (zero-shot foundation models run on the hand-picked sample only; see Sec.~\ref{sec:rq2} for Form ADV).",
             r"  Fund acc.\ is accuracy averaged over funds; AUC ranks",
             r"  BUY against SELL from each model's continuous score. Foundation models are zero-shot on each",
             r"  position's share history, except the trained classifier (mean of three seeds, fund accuracy only). Best value in each column in bold. The LSTM row is one seed; its three-seed means are \lsaccM\% and \lsaccA\% (ADV), so on ADV it only ties LightGBM.}",
             r"  \label{tab:rq1}", r"  \footnotesize", r"  \setlength{\tabcolsep}{2pt}",
             r"  \begin{tabular}{@{}lccccc@{}}", r"    \toprule", r"    Model & Accuracy & Macro-F1 & Fund acc. & ADV & AUC \\", r"    \midrule"]
    for i, (name, acc, f1, fa, fadv, au) in enumerate(rows):
        if i == 7:
            lines.append(r"    \midrule")
        vals = [acc, f1, fa, fadv, au]
        cells = []
        for k, (v, fmt) in enumerate(zip(vals, ["{:.1f}\\%", "{:.2f}", "{:.1f}\\%", "{:.1f}\\%", "{:.2f}"])):
            if np.isnan(v):
                cells.append("--")
                continue
            c = fmt.format(v * 100 if "%" in fmt else v)
            if abs(v - best[k]) < 1e-12:
                c = f"\\textbf{{{c}}}"
            cells.append(c)
        lines.append(f"    {name} & " + " & ".join(cells) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "rq1.tex").write_text("\n".join(lines) + "\n")
    m("aucchronosM", f"{auc['Chronos-2 (raw score)']:.2f}"); m("auctimesfmM", f"{auc['TimesFM 2.5 (raw score)']:.2f}")
    m("aucfintextM", f"{auc['Chronos finance-trained (raw score)']:.2f}"); m("auclgbM", f"{auc['LightGBM (p_buy - p_sell)']:.2f}")
    m("recentM", num(ex.loc["recent majority (last 8 quarters)", "mean_fund_accuracy"] * 100))
    m("lstmM", num(ms.loc["LSTM (pooled, 8-quarter sequences)", "mean_fund_accuracy"] * 100))
    m("logitM", num(ms.loc["logistic regression (pooled)", "mean_fund_accuracy"] * 100))
    m("ruleM", num(ms.loc["rule: BUY if the fund mostly bought last quarter", "mean_fund_accuracy"] * 100))
    m("chronosM", num(ch.loc["A", "mean_fund_accuracy"] * 100))
    m("chronosDM", num(ch.loc["D", "mean_fund_accuracy"] * 100))
    m("chronospooledM", num(ch.loc["A", "accuracy"] * 100))
    m("chronosholdM", num(ch.loc["A", "share_predicted_hold"] * 100))
    m("timesfmM", num(tf.iloc[0]["mean_fund_accuracy"] * 100))
    m("fintextM", num(tf.iloc[1]["mean_fund_accuracy"] * 100))
    pr = sq[sq["check"] == "their protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
    m("protlogitM", num(pr["logistic regression per fund"]))
    m("protlstmM", num(pr["LSTM per fund"]))
    m("protlogitgainM", num(pr["logistic regression per fund"] - pr["majority (per fund)"], sign=True))
    m("protlstmgainM", num(pr["LSTM per fund"] - pr["majority (per fund)"], sign=True))
    from robustness import style_groups
    st = P["fund"].map(style_groups())
    m("multiquantshareM", num(st.isin(["Multi-strategy", "Quantitative"]).mean() * 100, 0))
    hs = P.groupby("fund")["label"].apply(lambda x: (x == "HOLD").mean() * 100)
    for key, f in [("elliott", "Elliott Management"), ("icahn", "Icahn (Carl Icahn)"), ("pershing", "Pershing Square")]:
        m(f"hold{key}", num(hs[f], 0))
    m("holdpooledtestM", num((P["label"] == "HOLD").mean() * 100))
    T = pd.read_parquet(ROOT / S["M"][1] / "features.parquet", columns=["period", "holding_age"])
    m("medhistM", str(int(T.loc[T["period"] > "2021-12-31", "holding_age"].median())))
    F = pd.read_parquet(ROOT / S["M"][1] / "features.parquet", columns=["fund", "q"])
    qs = sorted(F["q"].unique())
    ntr = []
    for b in range(20, len(qs) - 7, 8):  # same blocks as robustness.py / rq1_sequence_models.py
        tr, te = F[F["q"].isin(qs[b - 20:b])], F[F["q"].isin(qs[b:b + 8])]
        ntr += [int((tr["fund"] == f).sum()) for f in te["fund"].unique()]
    m("medtrainM", f"{int(np.median(ntr)):,}")


def samples_table():
    """One full-width table: the five samples, their data, and RQ1 under the same pipeline."""
    C = pd.read_csv(ROOT / "experiments" / "compare_samples.csv").set_index("sample")
    def dif(name, tag):
        r = C.loc[name]
        m(f"diffgain{tag}", num(r["gain_points"], sign=True)); m(f"diffgainlo{tag}", num(r["gain_lo"]))
        m(f"diffgainhi{tag}", num(r["gain_hi"]))
        m(f"differr{tag}", num(r["error_reduction_pct"], sign=True)); m(f"differrlo{tag}", num(r["err_lo"]))
        m(f"differrhi{tag}", num(r["err_hi"]))
    dif("DIFF long-only minus hedge funds, hand-picked", "M")
    dif("DIFF long-only minus hedge funds, Form ADV", "A")
    dif("DIFF long-only without ETF sponsors minus hedge funds, hand-picked", "noetfM")
    dif("DIFF mutual funds, N-PORT minus hedge funds, hand-picked", "NM")
    dif("DIFF mutual funds in multi-fund families minus fund families (funds added up)", "NP")
    noetf = C.loc["long-only without ETF sponsors"]
    m("gainLnoetf", num(noetf["gain_points"], sign=True)); m("errredLnoetf", num(noetf["error_reduction_pct"], 0))
    st = pd.read_csv(ROOT / "experiments" / "short_training.csv").set_index("sample")
    stk = {"M": "hedge funds, hand-picked", "A": "hedge funds, Form ADV", "L": "long-only managers",
           "N": "mutual funds, N-PORT", "P": "fund families, N-PORT"}
    for k in ALL:
        r = st.loc[stk[k]]
        m(f"shortgain{k}", num(r["gain"], sign=True)); m(f"shortgainlo{k}", num(r["gain_lo"]))
        m(f"shortgainhi{k}", num(r["gain_hi"])); m(f"shorterr{k}", num(r["error_reduction_pct"], 0))
    m("shorterrmin", num(st["error_reduction_pct"].min(), 0)); m("shorterrmax", num(st["error_reduction_pct"].max(), 0))
    cols = []
    import json
    for k in ALL:
        cached = None
        if not (ROOT / S[k][1] / "labels.parquet").exists():  # not rebuilt here: use the saved summary
            cached = json.loads((ROOT / S[k][0] / "sample_stats.json").read_text())
            L = pd.DataFrame({"fund": pd.Series(dtype=str), "label": pd.Series(dtype=str)})
            T = pd.DataFrame({"fund": pd.Series(dtype=str), "period": pd.Series(dtype="datetime64[ns]")})
        else:
            L = proc(k, "labels.parquet")
            T = proc(k, "features.parquet")
        sh = L["label"].value_counts(normalize=True) * 100
        b = exp(k, "rq1_baselines.csv").set_index("model")
        bs = exp(k, "rq1_bootstrap.csv")
        f = bs[(bs["resampling"] == "by fund") & (bs["metric"] == "mean per-fund accuracy")].iloc[0]
        x = exp(k, "rq1_metrics.csv").iloc[0]
        xe = exp(k, "rq1_extra.csv").set_index("model")
        te = T[T["period"] > "2021-12-31"]
        c = {"funds": f"{L['fund'].nunique()} ({te['fund'].nunique()})", "labels": f"{len(L):,}",
             "mix": f"{sh.get('SELL', 0):.0f}/{sh.get('BUY', 0):.0f}/{sh.get('HOLD', 0):.0f}",
             "test": f"{len(te):,}",
             "train": "2013Q3--20Q4" if k in "MAL" else "2020Q1--21Q2",
             "base": f"{b.loc['majority', 'mean_fund_accuracy'] * 100:.1f}\\%",
             "lgb": f"{b.loc['lightgbm', 'mean_fund_accuracy'] * 100:.1f}\\%",
             "gain": f"{num(f['gain_points'], sign=True)} [{num(f['ci95_low'])}, {num(f['ci95_high'])}]",
             "err": f"{x['error_reduction_of_means'] * 100:.0f}\\%",
             # N-PORT already trains on the short window: repeat its main-window numbers
             "short": (f"{num(f['gain_points'], sign=True)} [{num(f['ci95_low'])}, {num(f['ci95_high'])}]" if k in "NP" else
                       f"{num(st.loc[stk[k], 'gain'], sign=True)} [{num(st.loc[stk[k], 'gain_lo'])}, {num(st.loc[stk[k], 'gain_hi'])}]"),
             "shorterr": (f"{x['error_reduction_of_means'] * 100:.0f}\\%" if k in "NP" else f"{st.loc[stk[k], 'error_reduction_pct']:.0f}\\%"),
             "fw": num(xe.loc["LightGBM, fund-weighted training", "mean_fund_gain"], sign=True),
             "oracle": (lambda o: f"{num(o['gain'], sign=True)} [{num(o['lo'])}, {num(o['hi'])}]")(exp(k, "oracle3.csv").set_index("rule").loc["oracle three-way (other-half modal label)"]),
             "lgbor": num(xe.loc["LightGBM + oracle fund buy share at t", "mean_fund_gain"], sign=True)}
        if cached:
            c.update({key: cached[key] for key in ["funds", "mix", "test"]})
        c["act"] = c["big"] = c["eauc"] = c["ehit"] = c["large"] = "--"
        if (ROOT / S[k][0] / "big_trades.csv").exists():
            bt = exp(k, "big_trades.csv")
            bt = bt[bt["task"] == "+-25% band"].iloc[0]
            c["large"] = f"{num(bt['gain'], sign=True)} [{num(bt['gain_lo'])}, {num(bt['gain_hi'])}]"
        if not cached:
            ch = L.loc[L["kind"] == "change", "change_pct"].abs()
            m(f"bigchange{k}", num((ch >= 0.25).mean() * 100, 0)); m(f"smallchange{k}", num((ch < 0.05).mean() * 100, 0))
        if (ROOT / S[k][0] / "entry_model.csv").exists():
            en = exp(k, "entry_model.csv").set_index("model")
            c["eauc"] = f"{en.loc['LightGBM', 'auc']:.2f} ({en.loc['re-enter past holdings', 'auc']:.2f})"
            c["ehit"] = f"{en.loc['LightGBM', 'hit_at_k'] * 100:.0f}\\% ({en.loc['base rate (random)', 'hit_at_k'] * 100:.0f}\\%)"
        if (ROOT / S[k][0] / "label_robustness.csv").exists():
            lr = exp(k, "label_robustness.csv").set_index("variant")["gain_points"]
            c["act"] = num(lr["active labels (net of fund-wide scaling)"], sign=True)
            c["big"] = num(lr["positions worth >= $1m at t-1"], sign=True)
        if (ROOT / S[k][0] / "rq1_robustness.csv").exists():
            r = exp(k, "rq1_robustness.csv")
            p = r[r["check"] == "Mimicking Finance protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
            c["prot"] = num(p["LightGBM per fund"] - p["majority (per fund)"], sign=True)
            c["pool"] = num(p["LightGBM pooled"] - p["majority (per fund)"], sign=True)
            bsr = r[r["check"] == "BUY vs SELL only"].set_index("model")["mean_fund_accuracy"]
            hbr = r[r["check"].str.startswith("HOLD band")].set_index("model")["mean_fund_accuracy"]
            c["bs"] = num((bsr["LightGBM"] - bsr["majority (per fund)"]) * 100, sign=True)
            c["hb"] = num((hbr["LightGBM"] - hbr["majority (per fund)"]) * 100, sign=True)
        else:
            c["prot"] = c["pool"] = c["bs"] = c["hb"] = "--"
        c["protlogit"] = c["protlstm"] = "--"
        if k == "M":
            sq = exp("M", "rq1_sequence_models.csv")
            pr = sq[sq["check"] == "their protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
            c["protlogit"] = num(pr["logistic regression per fund"] - pr["majority (per fund)"], sign=True)
            c["protlstm"] = num(pr["LSTM per fund"] - pr["majority (per fund)"], sign=True)
        cols.append(c)
        if cached:
            continue  # its label macros keep their earlier values
        m(f"labels{k}", f"{len(L):,}")
        m(f"fundsall{k}", str(L["fund"].nunique()))
        m(f"active{k}", str(te["fund"].nunique()))
        m(f"hold{k}", num(sh.get("HOLD", 0)))
    lines = [r"\begin{table*}[t]",
             r"  \caption{The five samples, identical pipeline (test 2022Q1--2026Q2). Gains: points of mean per-fund accuracy",
             r"  over each fund's majority action, 95\% intervals resampling funds. ``Same training window'' retrains every",
             r"  sample on 2020Q1--2021Q2, the N-PORT training window. The per-fund protocol of~\cite{cohen2026mimicking} (20 training,",
             r"  8 test quarters, four blocks 2018Q3--2026Q2) needs 28 quarters, so not N-PORT.}",
             r"  \label{tab:samples}", r"  \small", r"  \setlength{\tabcolsep}{4pt}",
             r"  \begin{tabular}{@{}lccccc@{}}", r"    \toprule",
             r"     & \multicolumn{2}{c}{Hedge funds (13F)} & Long-only & \multicolumn{2}{c}{Mutual funds (N-PORT)} \\",
             r"    \cmidrule(lr){2-3} \cmidrule(lr){5-6}",
             r"     & Hand-picked & Form ADV & managers (13F) & Individual funds & Fund families \\", r"    \midrule"]
    for label, key in [("Funds (active in test)", "funds"),
                       ("\\quad SELL/BUY/HOLD (\\%, all quarters)", "mix"), ("Test cases", "test"), ("Training window", "train"),
                       ("\\midrule Majority baseline", "base"), ("Gain [95\\% CI]", "gain"),
                       ("Baseline errors fixed", "err"),
("HOLD band $\\pm5\\%$, gain", "hb"),
                       ("Large trades only ($\\pm25\\%$ band), gain", "large"),
                       ("Labels net of fund-wide scaling, gain", "act"),
                       ("\\midrule Per-fund protocol of~\\cite{cohen2026mimicking}: LightGBM", "prot"),
                       ("\\quad pooled LightGBM", "pool"),
                       ("\\midrule Same training window: gain", "short"),
                       ("\\midrule New positions: AUC (re-entry rule)", "eauc"),
                       ("\\quad top-$k$ hit rate (random)", "ehit"),
                       ("\\midrule Oracle (fund's modal action at $t$), gain [95\\% CI]", "oracle"),
                       ("LightGBM + oracle buy share only, gain", "lgbor")]:
        lab = label.replace("\\midrule ", "")
        if label.startswith("\\midrule"):
            lines.append(r"    \midrule")
        lines.append(f"    {lab} & " + " & ".join(c[key] for c in cols) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"]
    (TAB / "samples.tex").write_text("\n".join(lines) + "\n")
    for c, k in zip(cols, "MALNP"):
        m(f"largecell{k}", c["large"])
    xs = {k: exp(k, "rq1_extra.csv").set_index("model") for k in ALL}
    for k in ALL:
        g = lambda model: xs[k].loc[model, "mean_fund_gain"]
        m(f"fundwtgain{k}", num(g("LightGBM, fund-weighted training"), sign=True))
        m(f"fundwtmed{k}", num(xs[k].loc["LightGBM, fund-weighted training", "median_fund_gain"]))
        m(f"nopeergain{k}", num(g("LightGBM without peer features"), sign=True))
        o3 = exp(k, "oracle3.csv").set_index("rule")
        m(f"oraclegain{k}", num(o3.loc["oracle three-way (other-half modal label)", "gain"], sign=True))
        m(f"oracletwo{k}", num(o3.loc["oracle two-way (buy vs sell)", "gain"], sign=True))
        m(f"lgboraclegain{k}", num(g("LightGBM + oracle fund buy share at t"), sign=True))
        m(f"lgboracle{k}", num(xs[k].loc["LightGBM + oracle fund buy share at t", "mean_fund_accuracy"] * 100))
        m(f"recentgain{k}", num(g("recent majority (last 8 quarters)"), sign=True))


def robust_table():
    sq = exp("M", "rq1_sequence_models.csv")
    pr = sq[sq["check"] == "their protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
    r = exp("M", "rq1_robustness.csv")
    p = r[r["check"] == "Mimicking Finance protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
    base = p["majority (per fund)"]
    bsr = r[r["check"] == "BUY vs SELL only"].set_index("model")
    hb = r[r["check"].str.startswith("HOLD band")].set_index("model")
    b = exp("M", "rq1_baselines.csv").set_index("model")
    rows = [("Rolling protocol: LightGBM per fund", base, p["LightGBM per fund"]),
            ("\\quad logistic regression per fund", pr["majority (per fund)"], pr["logistic regression per fund"]),
            ("\\quad LSTM per fund", pr["majority (per fund)"], pr["LSTM per fund"]),
            ("\\quad LightGBM pooled", base, p["LightGBM pooled"]),
            ("BUY vs.\\ SELL only (no HOLD)", bsr.loc["majority (per fund)", "mean_fund_accuracy"] * 100, bsr.loc["LightGBM", "mean_fund_accuracy"] * 100),
            ("HOLD band $\\pm5\\%$ instead of $\\pm1\\%$", hb.loc["majority (per fund)", "mean_fund_accuracy"] * 100, hb.loc["LightGBM", "mean_fund_accuracy"] * 100),
            ("Main result (Table~\\ref{tab:rq1})", b.loc["majority", "mean_fund_accuracy"] * 100, b.loc["lightgbm", "mean_fund_accuracy"] * 100)]
    lines = [r"\begin{table}[t]",
             r"  \caption{RQ1 robustness, hand-picked sample: mean per-fund accuracy of the per-fund majority",
             r"  baseline and each model. The rolling protocol follows~\cite{cohen2026mimicking}: 20 training and",
             r"  8 test quarters, four test blocks (2018Q3--2026Q2), one model per fund.}",
             r"  \label{tab:robust}", r"  \small", r"  \setlength{\tabcolsep}{3.5pt}",
             r"  \begin{tabular}{@{}lccc@{}}", r"    \toprule", r"    Check & Baseline & Model & Gain \\", r"    \midrule"]
    for i, (name, bb, mm) in enumerate(rows):
        if i == len(rows) - 1:
            lines.append(r"    \midrule")
        lines.append(f"    {name} & {bb:.1f}\\% & {mm:.1f}\\% & {num(mm - bb, sign=True)} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "robust.tex").write_text("\n".join(lines) + "\n")
    m("bsaucM", f"{bsr.loc['LightGBM', 'auc']:.2f}")


def style_table():
    s1 = exp("M", "rq1_by_style.csv").set_index("style")
    m("stms", num(s1.loc["Multi-strategy", "gain_points"], sign=True)); m("stq", num(s1.loc["Quantitative", "gain_points"], sign=True))
    m("stls", num(s1.loc["Long/short equity and growth", "gain_points"], sign=True)); m("stact", num(s1.loc["Activist / event-driven", "gain_points"], sign=True))
    s3 = exp("M", "rq3_by_style.csv").set_index("style")
    sz = exp("M", "rq3_style_portfolio_sizes.csv").set_index("style")
    order = ["Long/short equity and growth", "Activist / event-driven", "Multi-strategy", "Quantitative", "Macro / value"]
    lines = [r"\begin{table}[t]",
             r"  \caption{By fund style, hand-picked sample. RQ1: gain in mean per-fund accuracy over the majority",
             r"  baseline (points). RQ3: FF5 + momentum alpha of the spreads over the next quarter (\% per month,",
             r"  Newey--West $t$); dashes where the predicted or surprise portfolio holds a median of fewer than 10 stocks per quarter.}",
             r"  \label{tab:style}", r"  \small", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabular}{@{}lcccc@{}}", r"    \toprule",
             r"    Style (funds in test) & Funds & RQ1 gain & RQ3 sells & RQ3 buys \\", r"    \midrule"]
    small = []
    for st in order:
        n = int(s1.loc[st, "funds"])
        ok_s = min(sz.loc[st, "predicted_sell"], sz.loc[st, "surprise_sell"]) >= 10
        ok_b = min(sz.loc[st, "predicted_buy"], sz.loc[st, "surprise_buy"]) >= 10
        sells = f"{num(s3.loc[st, 'sells_alpha_pct'], 2, sign=True)} ({num(s3.loc[st, 'sells_t'])})" if ok_s else "--"
        buys = f"{num(s3.loc[st, 'buys_alpha_pct'], 2, sign=True)} ({num(s3.loc[st, 'buys_t'])})" if ok_b else "--"
        if not (ok_s and ok_b):
            small.append(st)
        lines.append(f"    {st.replace('Long/short equity and growth', 'Long/short equity, growth')} & {n} & "
                     f"{num(s1.loc[st, 'gain_points'], sign=True)} & {sells} & {buys} \\\\")
        key = {"Long/short equity and growth": "ls", "Activist / event-driven": "act", "Multi-strategy": "multi",
               "Quantitative": "quant", "Macro / value": "macro"}[st]
        m(f"style{key}gain", num(s1.loc[st, "gain_points"], sign=True))
        m(f"style{key}n", str(n))
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "style.tex").write_text("\n".join(lines) + "\n")
    m("multisellsalpha", num(s3.loc["Multi-strategy", "sells_alpha_pct"], 2, sign=True))
    m("multisellst", num(s3.loc["Multi-strategy", "sells_t"]))
    m("actbuystocks", num(sz.loc["Activist / event-driven", "predicted_buy"], 0))


def rq2_table():
    R = exp("M", "rq2_lightgbm.csv")
    names = {"+chronos": "Chronos-2 forecast", "+timesfm": "TimesFM forecast", "+news_prev": "News, previous quarter ($t-1$)",
             "+news_now": "News, same quarter ($t$)", "+news_late15_prev": "\\quad last 15 days of $t-1$ only",
             "+news_late15_now": "\\quad last 15 days of $t$ only", "+all": "Chronos-2 + all news",
             "+llm_prev": "LLM reading of news ($t-1$)", "+llm_now": "LLM reading of news ($t$)"}
    order = [("2022-2026Q2 (full test)", "+chronos"), ("2022-2026Q2 (full test)", "+timesfm"),
             ("2022-2023 (news window)", "+news_prev"), ("2022-2023 (news window)", "+news_late15_prev"),
             ("2022-2023 (news window)", "+news_now"), ("2022-2023 (news window)", "+news_late15_now"),
             ("2022-2023 (news window)", "+all"), ("2022-2023 (news window)", "+llm_prev"),
             ("2022-2023 (news window)", "+llm_now")]
    lines = [r"\begin{table}[t]",
             r"  \caption{RQ2: change in mean per-fund accuracy (points) when each input is added to LightGBM,",
             r"  hand-picked sample, with 95\% intervals from resampling funds (2,000 draws). News inputs are",
             r"  tested on 2022--2023, the test years with news data.}",
             r"  \label{tab:rq2}", r"  \small", r"  \setlength{\tabcolsep}{4pt}",
             r"  \begin{tabular}{@{}llc@{}}", r"    \toprule", r"    Added input & Years & Change [95\% CI] \\", r"    \midrule"]
    for w, mdl in order:
        r = R[(R["window"] == w) & (R["model"] == mdl)]
        if not len(r):
            continue
        r = r.iloc[0]
        yrs = "2022--26" if w.startswith("2022-2026") else "2022--23"
        lines.append(f"    {names[mdl]} & {yrs} & {num(r['gain_vs_base_points'], 2, sign=True)} "
                     f"[{num(r['ci95_low'], 2)}, {num(r['ci95_high'], 2)}] \\\\")
        key = {"+chronos": "chronos", "+timesfm": "timesfm", "+news_prev": "newsprev", "+news_now": "newsnow",
               "+news_late15_prev": "lateprev", "+news_late15_now": "latenow", "+all": "all",
               "+llm_prev": "llmprev", "+llm_now": "llmnow"}[mdl]
        m(f"rqtwo{key}", num(r["gain_vs_base_points"], 2, sign=True))
        m(f"rqtwo{key}lo", num(r["ci95_low"], 2))
        m(f"rqtwo{key}hi", num(r["ci95_high"], 2))
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "rq2.tex").write_text("\n".join(lines) + "\n")
    hi = R.loc[R["model"] != "base", "ci95_high"].max()
    m("rqtwomaxhi", num(hi, 2, sign=True))
    m("rqtwomaxhiabs", f"{np.ceil(hi * 2) / 2:g}")  # rounded up to the next half point, for prose


def rq3():
    A = exp("M", "rq3_factor_alphas.csv")
    def g(win, port, model):
        r = A[(A["window"] == win) & (A["portfolio"] == port) & (A["model"] == model)].iloc[0]
        return r["alpha_monthly"] * 100, r["t_NW"]
    for key, port in [("sells", "sell spread"), ("buys", "buy spread"), ("stocks", "Q1 - Q5")]:
        a, t = g("next_q", port, "raw mean"); m(f"raw{key}", num(a, 2, sign=True)); m(f"raw{key}t", num(t, 2))
        a, t = g("next_q", port, "FF5 + momentum"); m(f"ff{key}", num(a, 2, sign=True)); m(f"ff{key}t", num(t, 2))
        a, t = g("post_filing", port, "FF5 + momentum"); m(f"post{key}", num(a, 2, sign=True)); m(f"post{key}t", num(t, 2))
    rb = exp("M", "rq3_robustness.csv")
    m("rqthreepos", str(int((rb["alpha_ff5mom"] > 0).sum())))
    m("rqthreesig", str(int((rb["t_ff5mom"].abs() >= 1.96).sum())))
    m("rqthreemin", num(rb["alpha_ff5mom"].min() * 100, 2, sign=True))
    m("rqthreemax", num(rb["alpha_ff5mom"].max() * 100, 2, sign=True))
    pw = pd.read_csv(ROOT / "experiments" / "rq3_power.csv")
    for k, test in [("M", "main sample"), ("A", "adv sample"), ("L", "longonly sample")]:
        r = pw[(pw["test"] == test) & (pw["spread"] == "Q1 - Q5")].iloc[0]
        m(f"stockcilo{k}", num(r["ci_low"], 2)); m(f"stockcihi{k}", num(r["ci_high"], 2)); m(f"stockmde{k}", num(r["mde80"], 2))
    trade = pw[pw["test"].isin(["main sample", "adv sample", "longonly sample"]) & pw["spread"].isin(["sells", "buys"])]
    m("trademdelo", num(trade["mde80"].min(), 2)); m("trademdehi", num(trade["mde80"].max(), 2))
    st = pw[pw["test"].isin(["main sample", "adv sample", "longonly sample"]) & (pw["spread"] == "Q1 - Q5")]
    m("stockmdelo", num(st["mde80"].min(), 2)); m("stockmdehi", num(st["mde80"].max(), 2))
    m("tradecihimax", num(trade["ci_high"].max(), 2)); m("powmonths", str(int(pw["months"].iloc[0])))
    m("tradesematmin", num(trade["mde80"].min() / 2.8, 3)); m("tradesematmax", num(trade["mde80"].max() / 2.8, 3))
    for key, sp in [("sells", "sells"), ("buys", "buys")]:
        r = pw[(pw["test"] == "difference: hand-picked minus Form ADV") & (pw["spread"] == sp)].iloc[0]
        m(f"diffsample{key}", num(r["alpha_pct_month"], 2, sign=True)); m(f"diffsample{key}t", num(r["t"]))
        o = pw[pw["test"].str.startswith("hand-picked, funds also") & (pw["spread"] == sp)].iloc[0]
        n = pw[pw["test"].str.startswith("hand-picked, funds not") & (pw["spread"] == sp)].iloc[0]
        m(f"overlap{key}", num(o["alpha_pct_month"], 2, sign=True)); m(f"nonoverlap{key}", num(n["alpha_pct_month"], 2, sign=True))
    m("noverlap", pw[pw["test"].str.startswith("hand-picked, funds also")].iloc[0]["test"].split("(")[1].split()[0])
    mj = pw[pw["test"].str.startswith("main, surprise = against")]
    m("majsurprisemaxabst", num(mj["t"].abs().max()))


def mechanism():
    R = pd.read_csv(ROOT / "experiments" / "mechanism.csv")
    def g(sample, test):
        return R[(R["sample"] == sample) & (R["test"] == test)].iloc[0]
    for k, smp in [("M", "hedge funds, hand-picked"), ("A", "hedge funds, Form ADV"), ("L", "long-only")]:
        r = g(smp, "small minus large (within fund)")
        m(f"sml{k}", num(r["value"], sign=True)); m(f"smllo{k}", num(r["ci_low"])); m(f"smlhi{k}", num(r["ci_high"]))
        r = g(smp, "Spearman: gain vs. fund's median holdings")
        m(f"rhoholdings{k}", num(r["value"], 2, sign=True))
    for k, smp in [("M", "hedge funds, hand-picked minus long-only"), ("A", "hedge funds, Form ADV minus long-only")]:
        r = g(smp, "small-minus-large difference")
        m(f"smldiff{k}", num(r["value"], sign=True)); m(f"smldifflo{k}", num(r["ci_low"])); m(f"smldiffhi{k}", num(r["ci_high"]))


def rq3_main():
    R = pd.read_csv(ROOT / "experiments" / "rq3_v2.csv")
    smp = {"M": "hand-picked hedge funds", "A": "Form ADV hedge funds", "L": "long-only managers"}
    def row(k, test):
        return R[(R["sample"] == smp[k]) & (R["test"] == test)].iloc[0]
    def holm(ps):
        o = np.argsort(ps); n = len(ps); adj = np.empty(n); run = 0.0
        for rank, i in enumerate(o):
            run = max(run, min(1.0, (n - rank) * ps[i])); adj[i] = run
        return adj
    adjt = ["sells (size-momentum adjusted)", "buys (size-momentum adjusted)"]
    within = {k: holm(np.array([row(k, t)["p"] for t in adjt])) for k in "MAL"}
    allp = holm(np.array([row(k, t)["p"] for k in "MAL" for t in adjt]))
    allmap = {(k, t): allp[i] for i, (k, t) in enumerate((k, t) for k in "MAL" for t in adjt)}
    for k in "MAL":
        m(f"adjsells{k}", num(row(k, adjt[0])["mean_pct"], 2, sign=True)); m(f"adjsellst{k}", num(row(k, adjt[0])["t"]))
        m(f"adjsellsholm{k}", f"{within[k][0]:.2f}"); m(f"adjsellsholmall{k}", f"{allmap[(k, adjt[0])]:.2f}")
    def cell(k, test, hp=None):
        r = row(k, test)
        c = f"{num(r['mean_pct'], 2, sign=True)} ({num(r['t'])})"
        return c + (f" [{hp:.2f}]" if hp is not None else "")
    lines = [r"\begin{table}[t]",
             r"  \caption{RQ3: return spreads before disclosure, from the end of quarter $t$ to the day each",
             r"  fund's 13F for $t$ became public (at most 45 days); \% per window, averaged over \rqthreequartersM{} quarters,",
             r"  Newey--West $t$ in parentheses. Primary: each stock's return minus that of universe stocks in the same size and momentum",
             r"  tercile; Holm-adjusted $p$ within each sample in brackets. Secondary: in excess of the average universe stock.",
             r"  Positive values mean surprising trades did better.}",
             r"  \label{tab:rq3main}", r"  \footnotesize", r"  \setlength{\tabcolsep}{1pt}",
             r"  \begin{tabular}{@{}lccc@{}}", r"    \toprule",
             r"     & \multicolumn{2}{c}{Hedge funds} & Long-only \\ \cmidrule(lr){2-3}",
             r"     & Hand-picked & Form ADV & managers \\", r"    \midrule",
             r"    \multicolumn{4}{@{}l}{\emph{Primary (size--momentum matched)}} \\"]
    for idx, (label, test) in enumerate([("Sells (pred. $-$ surpr.)", adjt[0]), ("Buys (surpr. $-$ pred.)", adjt[1])]):
        lines.append(f"    {label} & " + " & ".join(cell(k, test, within[k][idx]) for k in "MAL") + r" \\")
    lines.append(r"    \multicolumn{4}{@{}l}{\emph{Secondary (vs.\ average stock)}} \\")
    for label, test in [("Sells", "sells"), ("Buys", "buys"), ("Stocks (Q1 $-$ Q5)", "stocks")]:
        lines.append(f"    {label} & " + " & ".join(cell(k, test) for k in "MAL") + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "rq3main.tex").write_text("\n".join(lines) + "\n")
    def g(k, test):
        return R[(R["sample"] == smp[k]) & (R["test"] == test)].iloc[0]
    for k in "MAL":
        for key, test in [("pdsells", "sells"), ("pdbuys", "buys"), ("pdstocks", "stocks"), ("pduncond", "unconditional"),
                          ("pdsellsch", "sells (size-momentum adjusted)"), ("pdsellsdl", "sells (missing = delisted, -30%)"),
                          ("pdsellsfill", "sells (missing filled from 13F prices)"), ("pdbuysfill", "buys (missing filled from 13F prices)")]:
            r = g(k, test)
            m(f"{key}{k}", num(r["mean_pct"], 2, sign=True)); m(f"{key}t{k}", num(r["t"]))
        m(f"pdsellsholm{k}", f"{g(k, 'sells')['p_holm']:.3f}")
        m(f"fillcov{k}", num(g(k, "fill coverage")["mean_pct"], 0))


def lstm_ci():
    r = pd.read_csv(ROOT / "experiments" / "rq1_lstm_ci.csv").iloc[0]
    m("lstmgainM", num(r["gain_points"], sign=True)); m("lstmloM", num(r["ci95_low"]))
    m("lstmhiM", num(r["ci95_high"])); m("lstmmedM", num(r["median_fund_gain"], sign=True))


def f1_numbers():
    b = pd.read_csv(ROOT / "experiments" / "rq1_baselines.csv").set_index("model")
    m("majfoneM", f"{b.loc['majority', 'macro_f1']:.2f}"); m("lgbfoneM", f"{b.loc['lightgbm', 'macro_f1']:.2f}")


def val_sens():
    for k, d in [("M", "experiments"), ("A", "experiments_adv"), ("L", "experiments_longonly")]:
        V = pd.read_csv(ROOT / d / "val_sensitivity.csv")
        es = V[V["variant"].str.startswith(("main", "validate"))]["gain_points"]
        m(f"vallo{k}", num(es.min(), 1)); m(f"valhi{k}", num(es.max(), 1))
        m(f"valthousand{k}", num(V[V["variant"].str.contains("1000")]["gain_points"].iloc[0], 1, sign=True))


def u2000():
    for k, d in [("M", "experiments_u2000"), ("A", "experiments_adv_u2000"), ("L", "experiments_longonly_u2000")]:
        b = pd.read_csv(ROOT / d / "rq1_bootstrap.csv")
        r = b[(b["resampling"] == "by fund") & (b["metric"] == "mean per-fund accuracy")].iloc[0]
        m(f"u{k}gain", num(r["gain_points"], sign=True)); m(f"u{k}lo", num(r["ci95_low"])); m(f"u{k}hi", num(r["ci95_high"]))


def who_departs():
    D = pd.read_csv(ROOT / "experiments" / "who_gains_departs.csv").set_index("sample")
    r = D.loc["hand-picked"]
    m("depsameM", str(int(r["funds_majority_95"]))); m("depnM", str(int(r["funds"])))
    m("depgainM", num(r["gain_depart"], sign=True)); m("deploM", num(r["ci_low"])); m("dephiM", num(r["ci_high"]))
    m("depgainA", num(D.loc["Form ADV", "gain_depart"], sign=True)); m("depgainL", num(D.loc["long-only", "gain_depart"], sign=True))


def fm_e2e():
    E = pd.read_csv(ROOT / "experiments" / "rq2_fm_e2e.csv").set_index("variant")
    r = E.loc["end-to-end fine-tuned encoder + classifier head + fund"]
    m("eetwoe", num(r["gain_points"], sign=True)); m("eetwoelo", num(r["ci_low"])); m("eetwoehi", num(r["ci_high"]))
    S = pd.read_csv(ROOT / "experiments" / "fm_lr_sweep.csv")
    m("fmswlo", num(S["gain_points"].min(), sign=True)); m("fmswhi", num(S["gain_points"].max(), sign=True))
    m("mlphead", num(E.loc["MLP head on frozen fine-tuned embeddings + fund", "gain_points"], sign=True))


def hetero():
    G = pd.read_csv(ROOT / "experiments" / "hetero_injection.csv").groupby("strength")["recovered_pct"].mean()
    m("hetlo", num(G.loc[0.2], 0)); m("hethi", num(G.loc[1.0], 0))


def news_cov():
    c = pd.read_csv(ROOT / "experiments" / "news_coverage.csv").iloc[0]
    m("newscov", num(c["cov_t"] * 100, 0))


def decomposition():
    D = pd.read_csv(ROOT / "experiments" / "decompose.csv").set_index(["sample", "part"])
    for p, k in [("habit", "dhab"), ("public", "dpub"), ("direction", "ddir"), ("selection", "dsel")]:
        m(k, num(D.loc[("hand-picked", p), "mean"], 0))


def within_spread():
    R = pd.read_csv(ROOT / "experiments" / "rq3_v2.csv")
    W = R[R.iloc[:, 1].astype(str).str.contains("within fund-quarter")]
    pcol = [c for c in R.columns if c.lower().startswith("p")][0]
    m("wsminp", f"{W[pcol].min():.2f}"); m("wsn", str(len(W)))


def eq_matched():
    E = pd.read_csv(ROOT / "experiments" / "equivalence_matched.csv").set_index("sample")
    m("eqmatchM", num(E.loc["hedge funds, hand-picked", "margin"])); m("eqmatchA", num(E.loc["hedge funds, Form ADV", "margin"]))


def long_history():
    R = pd.read_csv(ROOT / "experiments_long" / "rolling_by_year.csv")
    m("lhaccmin", num(R["acc_model"].min(), 0)); m("lhaccmax", num(R["acc_model"].max(), 0))
    pre = R[R["year"] <= 2012]
    m("lhpregain", num((pre["gain_points"] * pre["rows"]).sum() / pre["rows"].sum(), sign=True))
    m("lhfirst", str(int(R["year"].min())))
    H = pd.read_csv(ROOT / "experiments" / "fund_skill_holm.csv").set_index("sample")
    m("skillp", f"{H.loc['hand-picked','p']:.2f}"); m("skillpholm", f"{H['p_holm'].min():.2f}")


def within_auc():
    W = pd.read_csv(ROOT / "experiments" / "within_auc.csv").set_index("sample")
    r = W.loc["hand-picked"]
    m("wauc", f"{r['within_auc']:.2f}"); m("waucl", f"{r['ci_low']:.2f}"); m("wauch", f"{r['ci_high']:.2f}")
    m("waucA", f"{W.loc['Form ADV','within_auc']:.2f}"); m("waucL", f"{W.loc['long-only','within_auc']:.2f}")


def balanced_acc():
    B = pd.read_csv(ROOT / "experiments" / "balanced_acc.csv").set_index("sample")
    for k, n in [("M", "hand-picked"), ("A", "Form ADV"), ("L", "long-only")]:
        r = B.loc[n]
        m(f"bacc{k}", num(100 * r["bacc_lgb"])); m(f"baccgain{k}", num(100 * r["gain"], sign=True))
        m(f"baccgainlo{k}", num(100 * r["gain_lo"])); m(f"baccgainhi{k}", num(100 * r["gain_hi"]))


def crowding():
    C = pd.read_csv(ROOT / "experiments" / "crowding.csv").set_index("sample")
    for k, n in [("M", "hand-picked"), ("A", "Form ADV"), ("L", "long-only")]:
        r = C.loc[n]
        m(f"crowd{k}", num(r["diff"], sign=True)); m(f"crowdlo{k}", num(r["lo"])); m(f"crowdhi{k}", num(r["hi"]))


def aggregation():
    r = pd.read_csv(ROOT / "experiments" / "aggregation.csv").iloc[0]
    m("aggM", num(r["coef_multi"], sign=True)); m("agglo", num(r["lo"])); m("agghi", num(r["hi"]))


def exante():
    E = pd.read_csv(ROOT / "experiments" / "exante.csv").set_index("sample")
    for k, n in [("M", "hand-picked"), ("A", "Form ADV"), ("L", "long-only")]:
        r = E.loc[n]
        m(f"exlow{k}", num(r["gain_low"], sign=True)); m(f"exhigh{k}", num(r["gain_high"], sign=True))
        m(f"exdiff{k}", num(r["diff"], sign=True)); m(f"exdifflo{k}", num(r["diff_lo"])); m(f"exdiffhi{k}", num(r["diff_hi"]))
        m(f"exnlow{k}", str(int(r["n_low"]))); m(f"exnhigh{k}", str(int(r["funds"] - r["n_low"])))


def new_tests():
    K = [("M", "hand-picked"), ("A", "Form ADV"), ("L", "long-only")]
    E = pd.read_csv(ROOT / "experiments" / "econ_value.csv")
    for k, n in zip("MAL", ["hand-picked hedge funds", "Form ADV hedge funds", "long-only managers"]):
        g = E[(E["sample"] == n) & (E["series"] == "model gross")].iloc[0]
        m(f"econ{k}", num(100 * g["mean_q"], 2, sign=True)); m(f"econt{k}", num(g["t"], 1))
    R = pd.read_csv(ROOT / "experiments" / "regimes.csv").set_index("sample")
    for k, n in K:
        r = R.loc[n]; m(f"regdiff{k}", num(r["diff"], sign=True)); m(f"reglo{k}", num(r["ci_low"])); m(f"reghi{k}", num(r["ci_high"]))
    W = pd.read_csv(ROOT / "experiments" / "who_gains2.csv").set_index(["sample", "trait"])
    for k, n in K:
        for t, a in [("log_n_holdings", "nh"), ("turnover", "to")]:
            r = W.loc[(n, t)]; m(f"wg{a}{k}", num(r["coef_per_sd"], sign=True)); m(f"wg{a}lo{k}", num(r["ci_low"])); m(f"wg{a}hi{k}", num(r["ci_high"]))
    T = pd.read_csv(ROOT / "experiments" / "trade_size.csv")
    T = T[T["rows"] == "all"].set_index("sample")
    for k, n in K:
        r = T.loc[n]; m(f"tsr{k}", num(100 * r["r2_pooled"], 0)); m(f"tsmed{k}", num(100 * r["median_fund_r2"], 0))
        m(f"tslo{k}", num(100 * r["ci_low"], 0)); m(f"tshi{k}", num(100 * r["ci_high"], 0))


def lstm_seeds():
    E = ROOT / "experiments"
    fs = [E / "rq1_sequence_models.csv"] + [E / f"rq1_sequence_models_seed{k}.csv" for k in (1, 2, 3, 4)]
    v = []
    for f in fs:
        D = pd.read_csv(f)
        v.append(100 * D[(D["check"] == "main split") & D["model"].str.startswith("LSTM (pooled")]["mean_fund_accuracy"].iloc[0])
    v += list(100 * pd.read_csv(E / "lstm_ladder_full.csv").set_index("fund")[["8", "9"]].mean())  # R16 seeds (7 is the published run)
    v = pd.Series(v)
    m("lstmseedn", str(len(v))); m("lstmseedlo", num(v.min())); m("lstmseedhi", num(v.max())); m("lstmseedsd", num(v.std(), 2))


def fm_longhist():
    R = pd.read_csv(ROOT / "experiments" / "fm_longhist.csv").set_index("model")
    c, t = R.loc["Chronos-2 zero-shot"], R.loc["TimesFM zero-shot"]
    m("flhfunds", str(int(c["funds"]))); m("flhchr", num(c["fm_minus_habit"], sign=True)); m("flhtfm", num(t["fm_minus_habit"], sign=True))
    m("flhlgbm", num(c["lgbm_minus_habit"], sign=True))


def fundid_ablation():
    for k, d in [("M", "experiments"), ("A", "experiments_adv")]:
        R = pd.read_csv(ROOT / d / "fundid_ablation.csv").set_index("variant")
        m(f"abnoid{k}", num(R.loc["no fund identity", "gain"], sign=True)); m(f"abidonly{k}", num(R.loc["identity only", "gain"], sign=True))


def thr_calib():
    for k, d in [("M", "experiments"), ("A", "experiments_adv")]:
        G = pd.read_csv(ROOT / d / "threshold_grid.csv")
        for t, a in [(0.005, "a"), (0.02, "c"), (0.05, "d"), (0.10, "e")]:
            m(f"thr{a}{k}", num(G.loc[(G["tol"] - t).abs() < 1e-9, "gain_points"].iloc[0], sign=True))
        m(f"thrmin{k}", num(G["gain_points"].min(), sign=True))
    C = pd.read_csv(ROOT / "experiments" / "entry_calib.csv").set_index("metric")
    m("ecbrier", num(C.loc["brier", "value"], 3)); m("ecbrierbase", num(C.loc["brier, base-rate forecast", "value"], 3))
    m("ecprecone", num(100 * C.loc["precision top 1%", "value"], 0)); m("ecrecone", num(100 * C.loc["recall top 1%", "value"], 0))
    m("ecprecfive", num(100 * C.loc["precision top 5%", "value"], 0)); m("ecrecfive", num(100 * C.loc["recall top 5%", "value"], 0))
    d9 = C.loc["decile 9 predicted/observed"]
    m("ectoppred", num(100 * d9["value"], 0)); m("ectopobs", num(100 * d9["observed"], 0))


def book_context():
    for k, d in [("M", "experiments"), ("A", "experiments_adv")]:
        R = pd.read_csv(ROOT / d / "book_context.csv").set_index("model").loc["main + book context"]
        m(f"bookgain{k}", num(R["gain"], sign=True)); m(f"bookdiff{k}", num(R["diff_vs_main"], sign=True))
        m(f"bookdifflo{k}", num(R["diff_lo"])); m(f"bookdiffhi{k}", num(R["diff_hi"]))


def e2e_adv():
    R = pd.read_csv(ROOT / "experiments_adv" / "rq2_fm_e2e.csv").iloc[-1]
    m("eetwoeA", num(R["gain_points"], sign=True)); m("eetwoeloA", num(R["ci_low"])); m("eetwoehiA", num(R["ci_high"]))


def rq3_long():
    D = pd.read_csv(ROOT / "experiments" / "rq3_long.csv").set_index(["sample", "test"])
    for k, n in [("M", "hand-picked hedge funds"), ("A", "Form ADV hedge funds"), ("L", "long-only managers")]:
        for side, a in [("sells", "s"), ("buys", "b")]:
            r = D.loc[(n, f"{side} (size-momentum adjusted)")]
            m(f"lq{a}{k}", num(r["mean_pct"], 2, sign=True)); m(f"lqt{a}{k}", num(r["t"], 1))
            r = D.loc[(n, f"{side} (missing = delisted, -30%)")]
            m(f"lqdl{a}{k}", num(r["mean_pct"], 2, sign=True))
        m(f"lqn{k}", str(int(D.loc[(n, "sells"), "quarters"])))


def late_check():
    for k, d in [("M", "experiments"), ("A", "experiments_adv")]:
        R = pd.read_csv(ROOT / d / "late_filing_check.csv").set_index("variant").loc["drop rows using late-filed reports"]
        m(f"lategain{k}", num(R["gain"], sign=True)); m(f"latelo{k}", num(R["lo"])); m(f"latehi{k}", num(R["hi"]))
        m(f"latedrop{k}", num(100 * R["dropped_share_all"], 0))
        A0 = pd.read_csv(ROOT / d / "late_filing_check.csv").set_index("variant")
        m(f"latedroptest{k}", num(100 * (1 - A0.loc["drop rows using late-filed reports", "test_rows"] / A0.loc["all rows", "test_rows"]), 0))


def selection_test():
    for k, d in [("M", "experiments"), ("A", "experiments_adv")]:
        R = pd.read_csv(ROOT / d / "selection_test.csv").set_index("model")
        m(f"selcomb{k}", num(R.loc["combined", "within_auc"], 2)); m(f"selpos{k}", num(R.loc["position-only", "within_auc"], 2))
        m(f"selnull{k}", num(R.loc["combined", "null_p99"], 2))
        Mc = pd.read_csv(ROOT / d / "mechanical.csv").set_index("measure")
        m(f"mech{k}", num(Mc.loc["mech_gain_over_majority", "value"], sign=True))
        m(f"lgbmech{k}", num(Mc.loc["lgb_minus_mech", "value"], sign=True)); m(f"lgbmechlo{k}", num(Mc.loc["lgb_minus_mech", "lo"])); m(f"lgbmechhi{k}", num(Mc.loc["lgb_minus_mech", "hi"]))
        Nl = pd.read_csv(ROOT / d / "mech_nonlinear.csv").set_index("measure")
        m(f"gm{k}", num(Nl.loc["G(M) gain", "value"], sign=True)); m(f"gmlo{k}", num(Nl.loc["G(M) gain", "lo"])); m(f"gmhi{k}", num(Nl.loc["G(M) gain", "hi"]))
        e = Nl.loc["G(M+X) - G(M): extra information"]
        m(f"xinfo{k}", num(e["value"], sign=True)); m(f"xinfolo{k}", num(e["lo"])); m(f"xinfohi{k}", num(e["hi"]))
        Ho = pd.read_csv(ROOT / "experiments" / f"mech_holdout_{'adv' if k == 'A' else 'main'}.csv").set_index("measure").loc["G(X) - G(M)"]
        m(f"hoxinfo{k}", num(Ho["value"], sign=True)); m(f"hoxinfolo{k}", num(Ho["lo"])); m(f"hoxinfohi{k}", num(Ho["hi"]))
        if k == "A":  # robustness: Form ADV including late filings (pre-2026-12-17 primary)
            Pt = pd.read_csv(ROOT / "experiments_advlate" / "mech_nonlinear.csv").set_index("measure")
            m("lfgain", num(Pt.loc["published G(X) gain", "value"], sign=True)); m("lfgm", num(Pt.loc["G(M) gain", "value"], sign=True))
            pe = Pt.loc["published G(X) - G(M)"]
            m("lfxinfo", num(pe["value"], sign=True)); m("lfxinfolo", num(pe["lo"])); m("lfxinfohi", num(pe["hi"]))
        Em = pd.read_csv(ROOT / d / "exit_model.csv").set_index("measure")
        m(f"exrulelo{k}", num(Em.loc["lgb_minus_best_rule", "lo"], 3)); m(f"exrulehi{k}", num(Em.loc["lgb_minus_best_rule", "hi"], 3))
        m(f"exlgb{k}", num(Em.loc["lgb", "auc"], 2)); m(f"exsmall{k}", num(Em.loc["small", "auc"], 2))
        m(f"exsmalllo{k}", num(Em.loc["small", "lo"], 2)); m(f"exsmallhi{k}", num(Em.loc["small", "hi"], 2))
        X = pd.read_csv(ROOT / d / "exit_split.csv").set_index("measure")
        for key, nm in [("buys_vs_trims", "xtrim"), ("buys_vs_exits", "xexit"), ("exit_vs_retain", "xret")]:
            m(f"{nm}{k}", num(X.loc[key, "auc"], 2)); m(f"{nm}lo{k}", num(X.loc[key, "lo"], 2)); m(f"{nm}hi{k}", num(X.loc[key, "hi"], 2))


def e2e_rand():
    R = pd.read_csv(ROOT / "experiments" / "rq2_fm_e2e_randinit.csv").iloc[-1]
    m("eerand", num(R["gain_points"], sign=True)); m("eerandlo", num(R["ci_low"])); m("eerandhi", num(R["ci_high"]))


def decomp_table():
    rows = [("propensity rule (AUC only)", "Rule: past buys of the stock"), ("habit-only", "Fund-level only"), ("position history", "Position history only"),
            ("stock characteristics", "Stock characteristics only"), ("selection-only", "All position-level"),
            ("combined", "Combined (main model)"), ("two-stage", "Two-stage (predicted direction)"),
            ("oracle", "Oracle: + buy, sell shares")]
    D = {k: pd.read_csv(ROOT / d / "decomposition.csv").set_index("config") for k, d in [("A", "experiments_adv"), ("M", "experiments")]}
    def cell(k, c, col, fmt):
        R = D[k]
        if c not in R.index or (col in ("gain", "ll", "d") and pd.isna(R.loc[c].get("gain"))):
            return "--"
        return fmt(R.loc[c])
    g = lambda r: f"{r['gain']:+.1f} [{r['gain_lo']:.1f}, {r['gain_hi']:.1f}]".replace("-", "$-$")
    L = [r"\begin{table}[t]",
         r"  \caption{Decomposing the gain over habit (Form ADV; HP: hand-picked). Gain: points over the majority action; vs.\ combined: paired difference (95\% CIs resampling funds, and funds and quarters for differences); LL: log-loss improvement (\%); AUC: within fund-quarter, buys vs.\ sells. Oracle: shares from the other random half of the fund-quarter (no own label).}",
         r"  \label{tab:decomp}", r"  \footnotesize", r"  \setlength{\tabcolsep}{1.5pt}",
         r"  \begin{tabular}{@{}lccccc@{}}", r"    \toprule", r"    Information & Gain & vs.\ combined & LL & AUC & HP \\", r"    \midrule"]
    for c, name in rows:
        dv = lambda r: "--" if abs(r['diff_vs_comb']) < 1e-12 else f"{r['diff_vs_comb']:+.1f} [{r['diff_lo2']:.1f}, {r['diff_hi2']:.1f}]".replace("-", "$-$")
        gc = r"\gainA{} [\gainloA, \gainhiA]" if c == "combined" else cell('A', c, 'gain', g)
        L.append(f"    {name} & {gc} & {cell('A', c, 'd', dv)} & {cell('A', c, 'll', lambda r: f'{r.ll_skill_pct:.1f}'.replace('-', '$-$'))} & "
                 f"{cell('A', c, 'auc', lambda r: f'{r.within_auc:.2f}')} & {cell('M', c, 'gain', lambda r: f'{r.gain:+.1f}'.replace('-', '$-$'))} \\\\")
        if c == "two-stage":
            L.append(r"    \midrule")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "decomp.tex").write_text("\n".join(L) + "\n")


def conc_match():
    for k, d in [("M", "experiments"), ("A", "experiments_adv")]:
        C = pd.read_csv(ROOT / d / "concentration_test.csv")
        for dep, a in [("err_red", "er"), ("ll_imp", "ll")]:
            for ctrl, b in [("none", ""), ("entropy+logn+hist_q", "c")]:
                r = C[(C.dep == dep) & (C.controls == ctrl)].iloc[0]
                m(f"conc{a}{b}{k}", num(r["coef_per_10pp"], sign=True)); m(f"conc{a}{b}lo{k}", num(r["lo"])); m(f"conc{a}{b}hi{k}", num(r["hi"]))
                m(f"conc{a}{b}p{k}", num(r["p"], 2))
    PR = pd.read_csv(ROOT / "experiments_adv" / "decomposition.csv").set_index("config")
    m("propaucA", num(PR.loc["propensity rule (AUC only)", "within_auc"], 2))
    S = pd.read_csv(ROOT / "experiments_nqv2_long" / "match_sensitivity.csv").iloc[0]
    R = pd.read_csv(ROOT / "experiments_nqv2_long" / "match_rate_by_fund.csv")
    m("mrmedian", num(100 * R.match_rate.median(), 0)); m("mrrho", num(S["rho_gain"], 2)); m("mrp", num(S["p_rho"], 2))
    m("mrnhi", str(int(S["n_hi"]))); m("mrgainhi", num(S["gain_hi"], sign=True)); m("mrgainlo", num(S["gain_lo"], sign=True))
    m("mrdiff", num(S["diff"], sign=True)); m("mrdifflo", num(S["diff_lo"])); m("mrdiffhi", num(S["diff_hi"]))


def fm_paired():
    R = pd.read_csv(ROOT / "experiments" / "fm_pretrain_paired.csv").iloc[0]
    m("fmpre", num(R["pre_gain_v"], sign=True)); m("fmrand", num(R["rand_gain_v"], sign=True))
    m("fmpdiff", num(R["diff"], sign=True)); m("fmpdlo", num(R["lo"])); m("fmpdhi", num(R["hi"]))
    m("fmpdlotw", num(R["lo2"])); m("fmpdhitw", num(R["hi2"]))


def _dll(d):
    """Share of the global-frequency log-loss removed by each step (main order and alternatives)."""
    b = pd.read_csv(ROOT / d / "framework_baselines.csv").set_index("model")["logloss"]
    g = b["global majority"]
    chain = ["global majority", "fund majority (paper baseline)", "L1 + fund-level", "L2a + lagged actions",
             "L2 + position history", "L3 + stock characteristics (main)", "L4 + realized direction (diagnostic)"]
    out = {c: 100 * (b[a] - b[c]) / g for a, c in zip(chain[:-1], chain[1:])}
    out["rev_stock"] = 100 * (b["L1 + fund-level"] - b["R2 + stock characteristics (reversed order)"]) / g
    out["rev_pos"] = 100 * (b["R2 + stock characteristics (reversed order)"] - b["L3 + stock characteristics (main)"]) / g
    out["wra_first"] = 100 * (b["L1 + fund-level"] - b["P2 + weight, rank, age (position reversed)"]) / g
    out["lags_after"] = 100 * (b["P2 + weight, rank, age (position reversed)"] - b["L2 + position history"]) / g
    return out


def rq3_ci():
    R = pd.read_csv(ROOT / "experiments" / "rq3_v2.csv")
    smp = {"M": "hand-picked hedge funds", "A": "Form ADV hedge funds", "L": "long-only managers"}
    for k, name in smp.items():
        for key, test in [("rawsells", "sells"), ("adjsellsci", "sells (size-momentum adjusted)"), ("atten", "sells attenuation (raw - matched)")]:
            r = R[(R["sample"] == name) & (R["test"] == test)].iloc[0]
            m(f"{key}lo{k}", num(r["ci_low"], 2)); m(f"{key}hi{k}", num(r["ci_high"], 2))
            if key == "atten":
                m(f"atten{k}", num(r["mean_pct"], 2, sign=True))
    G = pd.read_csv(ROOT / "experiments_adv" / "framework_baselines.csv").set_index("model")
    m("globgainA", num(G.loc["global majority", "gain"], sign=True)); m("globgainloA", num(G.loc["global majority", "gain_lo"]))
    m("globgainhiA", num(G.loc["global majority", "gain_hi"]))
    G = pd.read_csv(ROOT / "experiments" / "framework_baselines.csv").set_index("model")
    m("globgainM", num(G.loc["global majority", "gain"], sign=True))
    G = pd.read_csv(ROOT / "experiments_adv" / "framework_baselines.csv").set_index("model").loc["L3 + stock characteristics (main)"]
    m("selcombloA", f"{G['auc_lo']:.2f}"); m("selcombhiA", f"{G['auc_hi']:.2f}")
    L = pd.read_csv(ROOT / "experiments_adv" / "framework_baselines.csv").set_index("model").loc["logistic (fund + last action)"]
    m("logitgainA", num(L["gain"], sign=True)); m("overlogitA", num(-L["diff_vs_main"], sign=True))
    m("overlogitloA", num(-L["diff_hi2"])); m("overlogithiA", num(-L["diff_lo2"]))


def roadmap():
    E = ROOT / "experiments"
    for k, b in [("A", "adv"), ("M", "main")]:
        H = pd.read_csv(E / f"holdout_2026q3_{b}.csv").iloc[0]
        m(f"hogain{k}", num(H["gain"], sign=True)); m(f"holo{k}", num(H["lo"])); m(f"hohi{k}", num(H["hi"]))
        m(f"hofunds{k}", str(int(H["funds"]))); m(f"hopos{k}", f"{int(H['positions']):,}"); m(f"hoauc{k}", num(H["within_auc"], 2))
        m(f"hohab{k}", num(H["habit_acc"])); m(f"homod{k}", num(H["model_acc"]))
    for k, d in [("A", "experiments_adv"), ("M", "experiments"), ("L", "experiments_longonly"), ("N", "experiments_nport"), ("F", "experiments_nportparent")]:
        Fb = pd.read_csv(ROOT / d / "framework_baselines.csv").set_index("model")
        m(f"cpmk{k}", num(Fb.loc["Markov (fund x last action)", "gain"], sign=True))
    bv = pd.read_csv(ROOT / "experiments_advpitv1" / "rq1_bootstrap.csv")
    bv = bv[(bv["resampling"] == "by fund") & (bv["metric"] == "mean per-fund accuracy")].iloc[0]
    m("pitvgain", num(bv["gain_points"], sign=True))
    Hs = pd.read_csv(E / "hold_share.csv").set_index("sample")
    m("holdpoolA", num(Hs.loc["adv", "pooled"])); m("holdfundA", num(Hs.loc["adv", "fund_mean"]))
    Dg = pd.read_csv(E / "holdout_diag.csv")
    g = lambda a, b: float(Dg[(Dg.model_trained_on == a) & (Dg.holdout_rows_from == b)]["gain"].iloc[0])
    m("hocommonold", num(g("late", "late"), sign=True))
    m("hotraineff", num(((g("late", "late") - g("ontime", "late")) + (g("late", "ontime") - g("ontime", "ontime"))) / 2))
    m("hofeateff", num(((g("late", "late") - g("late", "ontime")) + (g("ontime", "late") - g("ontime", "ontime"))) / 2))
    Hl = pd.read_csv(E / "holdout_2026q3_adv_latebuild.csv").iloc[0]
    m("hogainoldA", num(Hl["gain"], sign=True)); m("holooldA", num(Hl["lo"])); m("hohioldA", num(Hl["hi"]))
    for k, d in [("A", "experiments_adv"), ("M", "experiments")]:
        O = pd.read_csv(ROOT / d / "heldout_funds.csv").set_index("comparison")
        r = O.loc["unseen-fund model vs own-fund majority (reference)"]; m(f"unseen{k}", num(r["mean"], sign=True)); m(f"unseenlo{k}", num(r["lo"])); m(f"unseenhi{k}", num(r["hi"]))
        r = O.loc["unseen minus known"]; m(f"unkn{k}", num(r["mean"], sign=True)); m(f"unknlo{k}", num(r["lo"])); m(f"unknhi{k}", num(r["hi"]))
        Dl = _dll(d)
        m(f"dllfund{k}", num(Dl["fund majority (paper baseline)"])); m(f"dllone{k}", num(Dl["L1 + fund-level"]))
        m(f"dlllags{k}", num(Dl["L2a + lagged actions"])); m(f"dlltwo{k}", num(Dl["L2 + position history"]))
        m(f"dllthree{k}", num(Dl["L3 + stock characteristics (main)"])); m(f"dllfour{k}", num(Dl["L4 + realized direction (diagnostic)"]))
        m(f"dllrevstock{k}", num(Dl["rev_stock"])); m(f"dllrevpos{k}", num(Dl["rev_pos"]))
        m(f"dllwrafirst{k}", num(Dl["wra_first"])); m(f"dlllagsafter{k}", num(Dl["lags_after"]))
        ER = pd.read_csv(ROOT / d / "framework_errors.csv").iloc[0]; m(f"errswap{k}", num(100 * ER["buy_sell_swaps"], 0))
        Bf = pd.read_csv(ROOT / d / "framework_baselines.csv").set_index("model")
        m(f"bestbase{k}", num(Bf.loc[["Markov (fund x last action)", "logistic (fund + last action)", "smoothed fund-stock (alpha=5)"], "gain"].max(), sign=True))
        bb = Bf.loc[["Markov (fund x last action)", "logistic (fund + last action)", "smoothed fund-stock (alpha=5)"]].sort_values("gain").iloc[-1]
        m(f"bestbasegap{k}", num(-bb.diff_vs_main)); m(f"bestbasegaplo{k}", num(-bb.diff_hi2)); m(f"bestbasegaphi{k}", num(-bb.diff_lo2))
    S = pd.read_csv(E / "synthetic_framework.csv", keep_default_na=False).groupby("mechanism").mean(numeric_only=True)
    m("synnullmax", num(S.loc["null", ["fund_level", "position_history", "stock_chars", "realized_direction"]].abs().max()))
    m("synpos", num(S.loc["position habit", "position_history"], 0)); m("syndir", num(S.loc["direction shock", "realized_direction"], 0))
    m("synstock", num(S.loc["stock selection", "stock_chars"], 0))
    for c in (1, 2, 5):
        T = pd.read_csv(E / f"trade_size_clip{c}.csv"); r = T[(T["sample"] == "Form ADV") & (T["rows"] == "all")].iloc[0]
        m(f"tsclip{['', 'one', 'two', '', '', 'five'][c]}", num(100 * r["r2_pooled"], 0))


def framework_table():
    rows = [("global majority", "Global class frequencies", False), ("fund majority (paper baseline)", "Habit: fund majority", True), ("Markov (fund x last action)", "Habit: Markov", False),
            ("logistic (fund + last action)", "Habit: logistic", False),
            ("smoothed fund-stock (alpha=5)", "Habit: fund-stock frequencies", False),
            ("L1 + fund-level", "$L_1$: + fund-level", True), ("L2a + lagged actions", "$L_2$: + past actions", True),
            ("L2 + position history", "$L_3$: + weight, rank, age", True),
            ("L3 + stock characteristics (main)", "$L_4$: + stock chars (main)", True), ("L4 + realized direction (diagnostic)", "$L_5$: + realized direction$^\\dagger$", True)]
    D = {k: pd.read_csv(ROOT / d / "framework_baselines.csv").set_index("model") for k, d in [("A", "experiments_adv"), ("M", "experiments")]}
    m("Lonegain", num(D["A"].loc["L1 + fund-level"].gain, sign=True)); m("LonegainM", num(D["M"].loc["L1 + fund-level"].gain, sign=True))
    Dl = _dll("experiments_adv")
    neg = lambda x: x.replace("-0.0]", "0.0]").replace("-", "$-$")
    L = [r"\begin{table}[t]",
         r"  \caption{Where the gain over habit comes from (Form ADV; HP: hand-picked gain). Gain: points of mean per-fund accuracy over the fund-majority baseline (95\% CI resampling funds); vs.\ main: paired difference from the main model (CI resampling funds and quarters); $\Delta$LL: log-loss removed by each step, as a share of the global-frequency log-loss (a common denominator); AUC: within fund-quarter, buys vs.\ sells. $^\dagger$Diagnostic: realized shares from the other random half of the fund-quarter; its AUC is within halves, not comparable.}",
         r"  \label{tab:decomp}", r"  \footnotesize", r"  \setlength{\tabcolsep}{1.5pt}",
         r"  \begin{tabular}{@{}lccccc@{}}", r"    \toprule", r"    Model & Gain & vs.\ main & $\Delta$LL & AUC & HP \\", r"    \midrule"]
    for key, name, nested in rows:
        r = D["A"].loc[key]
        gain = neg(f"{r.gain:+.1f}") if key == "global majority" else "0" if key.startswith("fund majority") else (r"\gainA{} [\gainloA, \gainhiA]" if key.startswith("L3") else neg(f"{r.gain:+.1f} [{r.gain_lo:.1f}, {r.gain_hi:.1f}]"))
        vs = "--" if key.startswith("L3") else neg(f"{r.diff_vs_main:+.1f} [{r.diff_lo2:.1f}, {r.diff_hi2:.1f}]")
        dll = neg(f"{Dl[key]:.1f}") if nested else "--"
        hp = neg(f"{D['M'].loc[key].gain:+.1f}") if key == "global majority" else "0" if key.startswith("fund majority") else neg(f"{D['M'].loc[key].gain:+.1f}")
        L.append(f"    {name} & {gain} & {vs} & {dll} & {r.within_auc:.2f} & {hp} \\\\")
        if key.startswith("smoothed") or key.startswith("L3"):
            L.append(r"    \midrule")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (TAB / "decomp.tex").write_text("\n".join(L) + "\n")


def dgtw():
    R = pd.read_csv(ROOT / "experiments" / "rq3_dgtw.csv")
    r = R[(R["sample"] == "hand-picked hedge funds") & (R["test"] == "sells (size-momentum adjusted)")].iloc[0]
    m("dgtwsellsM", num(r["mean_pct"], 2, sign=True)); m("dgtwsellstM", num(r["t"], 1))
    A = R[R["test"].str.contains("adjusted")]
    m("dgtwmaxt", num(A["t"].abs().max(), 1))


def replication():
    B = pd.read_csv(ROOT / "experiments_nqv2_long" / "build_summary.csv").iloc[0]
    m("repmatch", num(B["cusip_match_pct"], 0)); m("repvalue", num(B["value_check_pct"], 0))
    m("repfunds", str(int(B["label_funds"]))); m("repfirst", str(int(B["first_year"])))
    Fz = pd.read_csv(ROOT / "experiments_nqv2_long" / "rq1_sequence_models_feasible.csv")
    Fz = Fz[Fz["check"] == "their protocol, feasible cases"]
    fg = Fz.groupby("model")["mean_fund_accuracy"].mean() * 100
    m("feaslstm", num(fg["LSTM per fund"])); m("feasbase", num(fg["majority (per fund)"]))
    m("feasshare", num(Fz["feasible_share"].dropna().median() * 100, 0))
    for k, d in [("", "experiments_nqv2_long"), ("clean", "experiments_nqclean_long"), ("vone", "experiments_nq_long")]:
        S = pd.read_csv(ROOT / d / "rq1_sequence_models.csv")
        S = S[S["check"] == "their protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
        m(f"rep{k}lstm", num(S["LSTM per fund"])); m(f"rep{k}base", num(S["majority (per fund)"]))
        R = pd.read_csv(ROOT / d / "rq1_robustness.csv")
        R = R[R["check"] == "Mimicking Finance protocol"].pivot_table(index="variant", columns="model", values="mean_fund_accuracy") * 100
        m(f"rep{k}pool", num(R["LightGBM pooled"].mean())); m(f"rep{k}max", num(R["LightGBM pooled"].max()))
        nq, npt = R[R.index < "2019"], R[R.index >= "2019"]
        m(f"rep{k}nqpool", num(nq["LightGBM pooled"].mean())); m(f"rep{k}nqbase", num(nq["majority (per fund)"].mean()))
        m(f"rep{k}nppool", num(npt["LightGBM pooled"].mean())); m(f"rep{k}npbase", num(npt["majority (per fund)"].mean()))
    b = pd.read_csv(ROOT / "experiments_nqv2_long" / "rq1_bootstrap.csv")
    r = b.iloc[0]
    m("repmain", num(r.iloc[2], sign=True)); m("repmainlo", num(r.iloc[3])); m("repmainhi", num(r.iloc[4]))
    C = pd.read_csv(ROOT / "data" / "fund_list_nqclean.csv")
    m("repnoisy", str(int((C["include"] == "no").sum())))


def scaling_labels():
    for k in "MAL":
        lr = exp(k, "label_robustness.csv").set_index("variant")
        a, b = lr.loc["active labels (net of fund-wide scaling)"], lr.loc["main labels"]
        m(f"actlo{k}", num(a["ci_low"])); m(f"acthi{k}", num(a["ci_high"]))
        m(f"actbase{k}", num(a["majority"])); m(f"actlgb{k}", num(a["lightgbm"]))
        m(f"actbasedrop{k}", num(b["majority"] - a["majority"]))


def dollar_weighted():
    D = pd.read_csv(ROOT / "experiments" / "dollar_weighted.csv").set_index("sample")
    for k, n in [("M", "hand-picked"), ("A", "Form ADV"), ("L", "long-only")]:
        r = D.loc[n]
        m(f"dw{k}", num(r["dollar_gain"], sign=True)); m(f"dwlo{k}", num(r["lo"])); m(f"dwhi{k}", num(r["hi"]))


def lsv():
    D = pd.read_csv(ROOT / "experiments" / "lsv_crowding.csv").set_index("sample")
    for k, n in [("M", "hand-picked"), ("A", "Form ADV"), ("L", "long-only")]:
        r = D.loc[n]
        m(f"lsv{k}", num(r["diff"], sign=True)); m(f"lsvlo{k}", num(r["lo"])); m(f"lsvhi{k}", num(r["hi"]))


def lstm_sweep():
    S = pd.read_csv(ROOT / "experiments" / "lstm_sweep.csv")
    m("lstmsw", num(100 * S.loc[S["chosen"], "fund_acc"].iloc[0]))
    m("lstmswlo", num(100 * S["fund_acc"].min())); m("lstmswhi", num(100 * S["fund_acc"].max()))


def rank_split():
    R = pd.read_csv(ROOT / "experiments" / "rank_split.csv").set_index(["sample", "ranks"])
    m("rkMbig", num(R.loc[("hand-picked", "1-500"), "gain_points"], sign=True))
    m("rkMsmall", num(R.loc[("hand-picked", "501-2000"), "gain_points"], sign=True))


def fm_probe():
    P = pd.read_csv(ROOT / "experiments" / "rq2_fm_probe.csv").set_index(["encoder", "head"])
    r = P.loc[("fine-tuned", "embeddings + fund identity")]
    m("probeft", num(r["gain_points"], sign=True)); m("probeftlo", num(r["ci_low"])); m("probefthi", num(r["ci_high"]))
    m("probezs", num(P.loc[("zero-shot", "embeddings only"), "gain_points"], sign=True))
    C = pd.read_csv(ROOT / "experiments" / "rq2_chrono_news.csv").set_index("model")
    for k, n in [("prev", "+chronobert_prev"), ("now", "+chronobert_now")]:
        m(f"cb{k}", num(C.loc[n, "gain_vs_base_points"], sign=True)); m(f"cb{k}lo", num(C.loc[n, "ci95_low"])); m(f"cb{k}hi", num(C.loc[n, "ci95_high"]))


def survivors():
    H = pd.read_parquet(ROOT / "data/processed_adv/holdings.parquet", columns=["fund", "period"])
    last = H.groupby("fund")["period"].max()
    m("advdead", str(int((last < pd.Timestamp("2026-03-31")).sum())))
    m("advdeadpre", str(int((last < pd.Timestamp("2022-01-01")).sum())))
    m("advn", str(int(len(last))))
    L = pd.read_parquet(ROOT / "data/processed_adv/labels.parquet", columns=["fund", "period"])
    L["period"] = pd.to_datetime(L["period"])
    m("advlab", str(int(L["fund"].nunique())))
    m("advtestfile", str(int((last >= pd.Timestamp("2022-01-01")).sum())))
    m("advtestlab", str(int(L.loc[L["period"] >= "2022-03-31", "fund"].nunique())))


def data_quality():
    q = pd.read_csv(ROOT / "experiments" / "data_quality.csv").iloc[0]
    m("splitlikepct", num(q["split_like_pct"], 1)); m("cusipchangen", str(int(q["cusip_change_n"])))
    m("cusipchangepct", num(q["cusip_change_pct"], 2))
    m("univtype", num(q["univ_removed_type"], 0)); m("univholders", num(q["univ_removed_holders"], 0))
    m("univnonequity", num(q["univ_removed_nonequity"], 0))
    m("filedthirtyone", num(q["filed_within31_pct"], 1)); m("filedfortyfive", num(q["filed_within45_pct"], 0))
    m("filinglagmedian", str(int(q["filing_lag_median"])))


def controls():
    C = pd.read_csv(ROOT / "experiments" / "positive_controls.csv")
    C = C[C["check"] != "synthetic injection"]  # superseded by the fund-level design (injection_test.py)
    I = pd.read_csv(ROOT / "experiments" / "injection_test.csv").groupby(["share_of_funds", "noise"]).mean(numeric_only=True)
    H = pd.read_csv(ROOT / "experiments" / "hard_injection.csv")
    lines = [r"\begin{table}[t]",
             r"  \caption{Can the pipeline find predictability where it exists? (HF: hedge funds.) Top: a random 25\% of hand-picked",
             r"  funds follows a planted rule; attainable gain over their majority baseline, the model's gain (points,",
             r"  mean of 3 draws) and the share recovered. \emph{Interaction}: BUY if momentum and size rank are on the",
             r"  same side of their medians (neither alone is informative); \emph{noisy}: BUY with probability",
             r"  $\sigma(k z)$, $z$ = standardized momentum; \emph{hidden}: uses the return two quarters back, not a",
             r"  model input. Bottom: gain (points, 95\% interval) when testing 2017--2019 (training",
             r"  2013Q3--2015) (\emph{Earlier period}); with the best of 20 LightGBM configurations chosen on",
             r"  2021 validation log-loss (\emph{Tuned}); and with the fixed settings of the main model (\emph{Main}).}",
             r"  \label{tab:controls}", r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabular}{@{}lccc@{}}", r"    \toprule",
             r"    Planted rule & Attainable & Model & Recovered \\", r"    \midrule"]
    e1 = I.loc[(0.25, 0.0)]
    lines.append(f"    One feature, exact & {num(e1['acc_rule'] - e1['acc_base'])} & {num(e1['acc_model'] - e1['acc_base'])} & {num(e1['recovered_share_pct'], 0)}\\% \\\\")
    full = H[H["strength"] == 1.0].groupby("rule")[["attainable_gain", "model_gain", "recovered_pct"]].mean()
    for rule, lab in [("interaction", "Interaction of two features"), ("noisy k=2.0", "Noisy, $k=2$"),
                      ("noisy k=1.0", "Noisy, $k=1$"), ("noisy k=0.5", "Noisy, $k=0.5$"),
                      ("hidden", "Hidden feature")]:
        r = full.loc[rule]
        lines.append(f"    {lab} & {num(r['attainable_gain'])} & {num(r['model_gain'])} & {num(r['recovered_pct'], 0)}\\% \\\\")
    w = H[(H["strength"] == 0.2) & (H["rule"] != "hidden")]
    lines.append(f"    Any of these, on 20\\% of positions & {num(w['attainable_gain'].mean())} & "
                 f"{num((w['model_gain'] - w['model_gain_other_funds']).mean(), sign=True)}$^a$ & -- \\\\")
    lines += [r"    \midrule", r"    Sample & Earlier period & Tuned & Main \\", r"    \midrule"]
    short = {"hedge funds, hand-picked": ("HF hand-picked", "M"), "hedge funds, Form ADV": ("HF Form ADV", "A"),
             "long-only managers": ("Long-only", "L")}
    for smp, (lab, kk) in short.items():
        e = C[(C["check"] == "earlier period") & (C["sample"] == smp)].iloc[0]
        t = C[(C["check"].str.startswith("tuned")) & (C["sample"] == smp)].iloc[0]
        bsm = exp(kk, "rq1_bootstrap.csv")
        f = bsm[(bsm["resampling"] == "by fund") & (bsm["metric"] == "mean per-fund accuracy")].iloc[0]
        cell = lambda r: f"{num(r['gain'], sign=True)} [{num(r['gain_lo'])}, {num(r['gain_hi'])}]"
        lines.append(f"    {lab} & {cell(e)} & {cell(t)} & {num(f['gain_points'], sign=True)} [{num(f['ci95_low'])}, {num(f['ci95_high'])}] \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              r"  \\[2pt]{\scriptsize $^a$ gain on planted funds minus gain on the other funds.}", r"\end{table}"]
    (TAB / "controls.tex").write_text("\n".join(lines) + "\n")
    m("injrecovered", num(I["recovered_share_pct"].min(), 0))
    m("injbaseten", num(I.loc[(0.10, 0.0), "acc_base"])); m("injmodelten", num(I.loc[(0.10, 0.0), "acc_model"]))
    m("injbasenoisy", num(I.loc[(0.10, 0.2), "acc_base"])); m("injmodelnoisy", num(I.loc[(0.10, 0.2), "acc_model"]))
    m("injrulenoisy", num(I.loc[(0.10, 0.2), "acc_rule"]))
    for k, smp in [("M", "hedge funds, hand-picked"), ("A", "hedge funds, Form ADV"), ("L", "long-only managers")]:
        e = C[(C["check"] == "earlier period") & (C["sample"] == smp)].iloc[0]
        t = C[(C["check"].str.startswith("tuned")) & (C["sample"] == smp)].iloc[0]
        m(f"early{k}", num(e["gain"], sign=True)); m(f"earlylo{k}", num(e["gain_lo"])); m(f"earlyhi{k}", num(e["gain_hi"]))
        m(f"earlyerr{k}", num(e["error_reduction_pct"], 0))
        m(f"tuned{k}", num(t["gain"], sign=True)); m(f"tunedlo{k}", num(t["gain_lo"])); m(f"tunedhi{k}", num(t["gain_hi"]))
    X = pd.read_csv(ROOT / "experiments" / "inference_extra.csv")
    for k in "MALNP":
        r = X[(X["sample"] == k) & X["test"].str.startswith("two-way")].iloc[0]
        m(f"twowaylo{k}", num(r["lo"])); m(f"twowayhi{k}", num(r["hi"]))
    r = X[X["test"] == "gain within 2022-2023"].iloc[0]
    m("newswindowgain", num(r["gain"], sign=True)); m("newswindowlo", num(r["lo"])); m("newswindowhi", num(r["hi"]))
    R = pd.read_csv(ROOT / "experiments" / "rq3_v2.csv")
    smp = {"M": "hand-picked hedge funds", "A": "Form ADV hedge funds", "L": "long-only managers"}
    for k, sname in smp.items():
        g = lambda t: R[(R["sample"] == sname) & (R["test"] == t)].iloc[0]
        for key, t in [("tqsells", "sells (trade quarter)"), ("tqbuys", "buys (trade quarter)")]:
            m(f"{key}{k}", num(g(t)["mean_pct"], 2, sign=True)); m(f"{key}t{k}", num(g(t)["t"]))
        mg = g("manager level: Spearman(gain, trade payoff)")
        m(f"mgrrho{k}", num(mg["mean_pct"], 2, sign=True)); m(f"mgrlo{k}", num(mg["ci_low"], 2)); m(f"mgrhi{k}", num(mg["ci_high"], 2))
        m(f"mgrn{k}", str(int(mg["count"])))
        m(f"pdsellsholmall{k}", f"{g('sells')['p_holm_all']:.3f}")
        for key, t in [("wfsells", "sells (within fund-quarter)"), ("cpsells", "sells (after filing, copier)"),
                       ("cpbuys", "buys (after filing, copier)")]:
            m(f"{key}{k}", num(g(t)["mean_pct"], 2, sign=True)); m(f"{key}t{k}", num(g(t)["t"]))
        m(f"rqthreequarters{k}", str(int(g("sells")["quarters"])))
    sz = exp("M", "rq3_style_portfolio_sizes.csv").set_index("style")
    nest = 0
    for st in sz.index:
        nest += int(min(sz.loc[st, "predicted_sell"], sz.loc[st, "surprise_sell"]) >= 10)
        nest += int(min(sz.loc[st, "predicted_buy"], sz.loc[st, "surprise_buy"]) >= 10)
    m("nstyletests", str(nest))


def extras():
    L = pd.read_csv(ROOT / "experiments" / "learning_curves.csv")
    tag = {"hedge funds, hand-picked": "M", "hedge funds, Form ADV": "A", "long-only managers": "L"}
    words = {6: "six", 12: "twelve", 20: "twenty"}
    for _, r in L.iterrows():
        k = tag[r["sample"]]
        w = words.get(int(r["train_quarters"]), "all")
        m(f"lc{w}{k}", num(r["gain"], sign=True)); m(f"lc{w}lo{k}", num(r["gain_lo"])); m(f"lc{w}hi{k}", num(r["gain_hi"]))
    m("lcallquarters", str(int(L["train_quarters"].max())))
    G = pd.read_csv(ROOT / "experiments" / "graded_injection.csv").groupby("rule_strength").mean(numeric_only=True)
    for st, w in [(0.55, "ff"), (0.60, "sixty"), (0.70, "seventy")]:
        m(f"grrec{w}", num(G.loc[st, "recovered_pct"], 0)); m(f"gratt{w}", num(G.loc[st, "attainable_gain"], 1))
        m(f"grgain{w}", num(G.loc[st, "model_gain"], 1, sign=True))
    W = pd.read_csv(ROOT / "experiments" / "rq1_weights.csv").set_index("check")
    r = W.loc["excluding multi-strategy and quant"]
    m("exmqgain", num(r["gain"], sign=True)); m("exmqlo", num(r["lo"])); m("exmqhi", num(r["hi"])); m("exmqn", str(int(r["funds"])))
    r = W.loc["dollar-weighted within fund"]
    m("dwgain", num(r["gain"], sign=True)); m("dwlo", num(r["lo"])); m("dwhi", num(r["hi"]))
    Mc = pd.read_csv(ROOT / "experiments" / "mechanism.csv")
    for k, smp in [("M", "hedge funds, hand-picked"), ("A", "hedge funds, Form ADV"), ("L", "long-only")]:
        r = Mc[(Mc["sample"] == smp) & (Mc["test"] == "Spearman: gain vs. fund's median holdings")].iloc[0]
        m(f"rhoholdingslo{k}", num(r["ci_low"], 2)); m(f"rhoholdingshi{k}", num(r["ci_high"], 2))


def dm_numbers():
    """Diebold-Mariano tests (experiments/dm_tests.csv, src/dm_test.py)."""
    D = pd.read_csv(ROOT / "experiments" / "dm_tests.csv")
    acc = D[(D["metric"] == "accuracy") & (D["model"] == "LightGBM")].set_index("sample")
    ll = D[(D["metric"] == "log-loss") & (D["model"] == "LightGBM")].set_index("sample")
    m("dmtM", num(acc.loc["M", "dm_t"])); m("dmposM", str(int(acc.loc["M", "quarters_positive"])))
    m("dmqM", str(int(acc.loc["M", "quarters"])))
    m("dmtminall", num(acc["dm_t"].min())); m("dmlltmin", num(ll["dm_t"].min()))
    m("dmposmin", str(int(acc["quarters_positive"].min())))
    t = D[(D["sample"] == "M") & (D["model"] != "LightGBM")].set_index("model")
    m("dmtchronos", num(t.loc["Chronos-2", "dm_t"])); m("dmpchronos", f"{t.loc['Chronos-2', 'p_two_sided']:.3f}")
    m("dmposchronos", str(int(t.loc["Chronos-2", "quarters_positive"])))
    m("dmttimesfm", num(t.loc["TimesFM 2.5", "dm_t"])); m("dmpostimesfm", str(int(t.loc["TimesFM 2.5", "quarters_positive"])))
    m("dmtfintext", num(t.loc["Chronos, finance-trained", "dm_t"]))
    m("dmpfintext", f"{t.loc['Chronos, finance-trained', 'p_two_sided']:.2f}")


def weak_numbers():
    """Weak planted signals (experiments/weak_injection.csv, src/weak_injection.py)."""
    W = pd.read_csv(ROOT / "experiments" / "weak_injection.csv")
    g = W.groupby("rule_strength").mean()
    m("weakattlo", num(g["attainable_gain"].min())); m("weakatthi", num(g["attainable_gain"].max()))
    m("weakgainlo", num(g["model_gain"].min())); m("weakgainhi", num(g["model_gain"].max()))
    m("weakotherlo", num(g["model_gain_other_funds"].min())); m("weakotherhi", num(g["model_gain_other_funds"].max()))
    m("weakdraws", str(len(W))); m("weakabove", str(int((W["model_gain"] > W["model_gain_other_funds"]).sum())))


def firm_numbers():
    """Firm characteristics as extra features (src/firm_chars.py, src/rq1_firmchars.py)."""
    import firm_chars as FC
    R = pd.concat([pd.read_csv(ROOT / e / "rq1_firmchars.csv") for e, _ in S.values()])
    A = R[R["subset"] == "all test positions"].set_index("sample")
    m("firmn", str(len(FC.FEATURES)))
    mm = A.loc["main"]
    m("firmextraM", num(mm["extra"], 2, sign=True)); m("firmextraloM", num(mm["extra_lo"], 2)); m("firmextrahiM", num(mm["extra_hi"], 2))
    m("firmdmtM", num(mm["dm_t_extra"])); m("firmdmpM", f"{mm['dm_p_extra']:.2f}")
    ps = A["dm_p_extra"].sort_values().to_numpy()
    holm = max(min(1, ps[i] * (len(ps) - i)) for i in range(1))  # smallest p, Holm across the samples
    m("firmholmM", f"{holm:.2f}")
    m("firmextramax", num(A["extra"].max(), 2, sign=True)); m("firmerrmax", num(A["err_fixed_firm"].max()))
    m("firmcovM", num(mm["coverage_fundamentals"] * 100, 0))


def big_yearly_numbers():
    """Large trades and exits (src/big_trades.py); yearly retraining (src/yearly_retrain.py)."""
    B = pd.concat([pd.read_csv(ROOT / e / "big_trades.csv") for e, _ in S.values()])
    band = B[B["task"] == "+-25% band"].set_index("sample")
    ex = B[B["task"] == "full exits"].set_index("sample")
    b = band.loc["main"]
    m("bigM", num(b["gain"], sign=True)); m("bigloM", num(b["gain_lo"])); m("bighiM", num(b["gain_hi"]))
    m("bigerrM", num(b["err_fixed"], 0))
    others = band.drop("main")
    m("bigmin", num(others["gain"].min(), sign=True)); m("bigmax", num(others["gain"].max(), sign=True))
    m("exitaucmin", f"{ex['auc'].min():.2f}"); m("exitaucmax", f"{ex['auc'].max():.2f}")
    m("exitbasemin", f"{ex['auc_fund_rate'].min():.2f}"); m("exitbasemax", f"{ex['auc_fund_rate'].max():.2f}")
    Y = pd.concat([pd.read_csv(ROOT / e / "yearly_retrain.csv") for e, _ in S.values()]).set_index("sample")
    y = Y.loc["main"]
    m("yrdiffM", num(y["yearly_minus_static"], sign=True)); m("yrpM", f"{y['dm_p_vs_static']:.3f}")
    m("yrgainM", num(y["gain"], sign=True)); m("yrgainloM", num(y["gain_lo"])); m("yrgainhiM", num(y["gain_hi"]))
    m("yrerrM", num(y["err_fixed"], 0))
    m("yrerrmin", num(Y["err_fixed"].min(), 0)); m("yrerrmax", num(Y["err_fixed"].max(), 0))


def llm_numbers():
    """LLM reading of news (rq2_models.py) and the memorization check (llm_memorization.py)."""
    import json
    L = pd.read_csv(ROOT / "experiments" / "llm_memorization.csv").iloc[0]
    m("llmmemnamed", f"{L['rank_corr_named']:.2f}".replace("-0.00", "0.00"))
    m("llmmemanon", f"{L['rank_corr_anon']:.2f}".replace("-", "\\ensuremath{-}"))
    m("llmmemgap", f"{L['gap_named_minus_anon']:.3f}")
    m("llmmemt", f"{L['t_gap']:.1f}")
    m("llmmemp", f"{L['p_gap']:.3f}")
    m("llmmempos", f"{int(L['quarters_gap_positive'])}")
    m("llmmemq", f"{int(L['quarters'])}")
    m("llmmemn", f"{int(L['stock_quarters']):,}")
    m("llmmemsame", num(L["same_outlook_share"] * 100, 0))
    rows = [json.loads(x) for f in sorted((ROOT / "data" / "processed" / "llm").glob("*.jsonl")) for x in open(f)]
    named = [r for r in rows if r.get("outlook") is not None]
    if not rows:
        return  # LLM outputs not rebuilt here: keep the earlier counts
    m("llmjobs", f"{len(rows):,}")
    m("llmunread", num((1 - len(named) / len(rows)) * 100, 1))


def new_checks():
    """Third-review additions: equivalence, label robustness, harder planted signals,
    fine-tuned foundation model, trade-quarter returns, gap figure."""
    E = ROOT / "experiments"
    q = pd.read_csv(E / "equivalence.csv")
    code = {"hand-picked": "M", "Form ADV": "A", "long-only": "L", "N-PORT funds": "N", "N-PORT families": "P"}
    for _, r in q.iterrows():
        a, b = code[r["hedge_sample"]], code[r["comparison"]]
        m(f"eqmargin{a}{b}", num(r["equivalence_margin"]))
        m(f"eqlo{a}{b}", num(r["ci90_low"])); m(f"eqhi{a}{b}", num(r["ci90_high"]))
    for k in "MAL":
        L = exp(k, "label_robustness.csv").set_index("variant")
        m(f"activegain{k}", num(L.loc["active labels (net of fund-wide scaling)", "gain_points"], sign=True))
        m(f"relab{k}", num(L.loc["active labels (net of fund-wide scaling)", "relabelled_share"] * 100, 0))
        big = L.loc["positions worth >= $1m at t-1"]
        m(f"bigposgain{k}", num(big["gain_points"], sign=True))
        m(f"smallexit{k}", num(big["small_share_of_exits"] * 100, 0))
        m(f"smallrows{k}", num(big["small_share_of_rows"] * 100, 0))
    H = pd.read_csv(E / "hard_injection.csv")
    full = H[H["strength"] == 1.0].groupby("rule")["recovered_pct"].mean()
    m("hardint", num(full["interaction"], 0))
    noisy = full[[i for i in full.index if i.startswith("noisy")]]
    m("hardnoisylo", num(noisy.min(), 0)); m("hardnoisyhi", num(noisy.max(), 0))
    m("hardhidden", num(full["hidden"], 0))
    w = H[(H["strength"] == 0.2) & (H["rule"] != "hidden")].copy()
    w["d"] = w["model_gain"] - w["model_gain_other_funds"]
    m("hardweakatt", num(w["attainable_gain"].mean()))
    m("hardweakdiff", num(w["d"].mean(), sign=True))
    m("hardweakpos", str(int((w["d"] > 0).sum()))); m("hardweakn", str(len(w)))
    F = pd.read_csv(E / "rq2_fm_finetune.csv").set_index("model")
    zs, ft = F.loc["Chronos-2 zero-shot (own + returns)"], F.loc["Chronos-2 fine-tuned (own + returns)"]
    m("zspooled", num(zs["accuracy"] * 100)); m("ftpooled", num(ft["accuracy"] * 100))
    m("zsfund", num(zs["mean_fund_accuracy"] * 100)); m("ftfund", num(ft["mean_fund_accuracy"] * 100))
    m("zsauc", f"{zs['auc_buy_vs_sell']:.3f}"); m("ftauc", f"{ft['auc_buy_vs_sell']:.3f}")
    m("embgainzs", num(F.loc["LightGBM + Chronos-2 embeddings (zero-shot)", "gain_vs_main_lightgbm"], 2, sign=True))
    m("embgainft", num(F.loc["LightGBM + Chronos-2 embeddings (fine-tuned)", "gain_vs_main_lightgbm"], 2, sign=True))
    R = pd.read_csv(E / "rq3_v2.csv")
    sm = {"hand-picked hedge funds": "M", "Form ADV hedge funds": "A", "long-only managers": "L"}
    for sname, k in sm.items():
        for test, tag in [("sells (trade quarter)", "tqsells"), ("buys (trade quarter)", "tqbuys")]:
            r = R[(R["sample"] == sname) & (R["test"] == test)].iloc[0]
            m(f"{tag}{k}", num(r["mean_pct"], 2, sign=True)); m(f"{tag}t{k}", num(r["t"]))
    for k in "MAL":
        en = exp(k, "entry_model.csv").set_index("model")
        m(f"entryauc{k}", f"{en.loc['LightGBM', 'auc']:.2f}")
        m(f"entryreauc{k}", f"{en.loc['re-enter past holdings', 'auc']:.2f}")
        m(f"entrypopauc{k}", f"{en.loc['peer popularity', 'auc']:.2f}")
        m(f"entryhit{k}", num(en.loc["LightGBM", "hit_at_k"] * 100, 0))
        m(f"entryrehit{k}", num(en.loc["re-enter past holdings", "hit_at_k"] * 100, 0))
        m(f"entrybase{k}", num(en.loc["base rate (random)", "hit_at_k"] * 100, 0))
        r = en.loc["returns: surprising minus expected new positions (pre-disclosure, %)"]
        m(f"entryret{k}", num(r["spread_pct"], 2, sign=True)); m(f"entryrett{k}", num(r["t"]))
        m(f"entrynew{k}", f"{int(en.loc['info', 'entries_test']):,}")
    R3 = pd.read_csv(E / "rq3_v2.csv")
    pr = R3[(R3["family"] == "primary")]
    hp = pr[(pr["sample"] == "hand-picked hedge funds") & (pr["test"] == "sells")].iloc[0]
    m("pdsellsbootM", f"{hp['p_block_boot']:.3f}")
    others = pr.drop(hp.name)
    m("bootminother", f"{others['p_block_boot'].min():.2f}")
    G = pd.read_csv(E / "gap71.csv")
    ours = G[~G["setting"].str.startswith("Cohen") & ~G["setting"].str.contains("oracle")]
    m("gapbest", num(ours["model"].max())); m("gapbesterr", num(((ours["model"] - ours["baseline"]) / (100 - ours["baseline"])).max() * 100, 0))
    orc = G[G["setting"].str.contains("oracle")]
    if len(orc):
        m("gaporacle", num(orc["model"].iloc[0]))


def shapley_rq3ho():
    for k, d in [("A", "experiments_adv"), ("M", "experiments")]:
        S = pd.read_csv(ROOT / d / "shapley.csv").set_index("group")
        for key, g in [("lag", "lagged actions"), ("wra", "weight, rank, age"), ("stock", "stock characteristics")]:
            m(f"sh{key}{k}", num(S.loc[g, "pct_of_L0"])); m(f"sh{key}lo{k}", num(S.loc[g, "pct_lo"])); m(f"sh{key}hi{k}", num(S.loc[g, "pct_hi"]))
    R = pd.read_csv(ROOT / "experiments" / "rq3_holdout_2026q3.csv")
    for k, smp in [("M", "hand-picked"), ("A", "Form ADV")]:
        for t in ("sells", "buys"):
            r = R[(R["sample"] == smp) & (R["benchmark"] == "matched") & (R["test"] == t)].iloc[0]
            m(f"ho{t}{k}", num(r["spread_pct"], 2, sign=True)); m(f"ho{t}lo{k}", num(r["lo"], 2)); m(f"ho{t}hi{k}", num(r["hi"], 2))
            m(f"ho{t}p{k}", f"{r['p_two_sided']:.2f}".lstrip("0"))


def review8():
    """2026-12-17 'path to 8': heterogeneity, TOST, mechanics across samples, Chronos seeds."""
    H = pd.read_csv(ROOT / "experiments" / "heterogeneity.csv")
    key = {"hand-picked": "M", "Form ADV": "A", "long-only": "L", "N-PORT": "N"}
    for smp, k in key.items():
        h = H[H["sample"] == smp].set_index("measure")
        if h.empty:
            continue
        r = h.loc["Spearman gain H1 vs H2"]; m(f"hrho{k}", num(r.value, 2)); m(f"hrholo{k}", num(r.lo, 2)); m(f"hrhohi{k}", num(r.hi, 2))
        for hh in ["H1", "H2", "all"]:
            r = h.loc[f"low-minus-high concentration gap, {hh}"]; t = {"H1": "one", "H2": "two", "all": "all"}[hh]
            m(f"hgap{t}{k}", num(r.value, 1, sign=True)); m(f"hgap{t}lo{k}", num(r.lo, 1)); m(f"hgap{t}hi{k}", num(r.hi, 1))
        for c, nm in [("OLS coef low", "hlow"), ("OLS coef activity (per SD)", "hact")]:
            r = h.loc[c]; m(f"{nm}{k}", num(r.value, 1, sign=True)); m(f"{nm}lo{k}", num(r.lo, 1)); m(f"{nm}hi{k}", num(r.hi, 1))
    T = pd.read_csv(ROOT / "experiments" / "tost_extra.csv")
    for smp, k in key.items():
        t = T[(T["sample"] == smp)].set_index("measure")
        if t.empty:
            continue
        m(f"tostx{k}", num(t.loc["extra information G(M+X)-G(M)", "min_equiv_margin"], 1))
        m(f"tostmed{k}", num(t.loc["median fund gain (LightGBM - majority)", "hi90"], 1))
    for k, d in [("L", "experiments_longonly"), ("N", "experiments_nport")]:
        Nl = pd.read_csv(ROOT / d / "mech_nonlinear.csv").set_index("measure")
        m(f"gm{k}", num(Nl.loc["G(M) gain", "value"], sign=True))
        e = Nl.loc["G(M+X) - G(M): extra information"]
        m(f"xinfo{k}", num(e["value"], sign=True)); m(f"xinfolo{k}", num(e["lo"])); m(f"xinfohi{k}", num(e["hi"]))
    for k, d in [("A", "experiments_adv"), ("M", "experiments"), ("L", "experiments_longonly"), ("N", "experiments_nport")]:
        Nl = pd.read_csv(ROOT / d / "mech_nonlinear.csv").set_index("measure")
        if "extra information, fund x quarter CI" in Nl.index:
            e = Nl.loc["extra information, fund x quarter CI"]; m(f"xinfotwlo{k}", num(e["lo"])); m(f"xinfotwhi{k}", num(e["hi"]))
    S = pd.read_csv(ROOT / "experiments" / "fm_seed_paired.csv")
    m("fmseedmean", num(S.chronos_gain.mean(), sign=True)); m("fmseedmin", num(S.chronos_gain.min(), sign=True)); m("fmseedmax", num(S.chronos_gain.max(), sign=True))
    m("fmseedlgb", num(S.lgbm_gain_same_cells.iloc[0], sign=True)); m("fmseeddiff", num(S.lgbm_minus_chronos.mean(), sign=True))
    m("fmseeddifflo", num(S.lgbm_minus_chronos.min(), sign=True)); m("fmseeddiffhi", num(S.lgbm_minus_chronos.max(), sign=True))

    # cross-population decomposition on matched rows (cross_population.py) overrides gm/xinfo/tost so arithmetic reconciles
    C = pd.read_csv(ROOT / "experiments" / "cross_population.csv").set_index("population")
    for pop, k in [("Form ADV hedge funds", "A"), ("hand-picked hedge funds", "M"), ("long-only managers", "L"), ("N-PORT funds", "N"), ("N-PORT fund families", "F")]:
        r = C.loc[pop]
        m(f"cpmaj{k}", num(r.majority_acc)); m(f"cpacc{k}", num(r.lightgbm_acc)); m(f"cpfunds{k}", str(int(r.funds)))
        for a, nm in [("habit", "cphab"), ("lm", "cplm"), ("gm", "cpgm"), ("lightgbm", "cpfull")]:
            m(f"{nm}{k}", num(r[f"{a}_gain"], sign=True)); m(f"{nm}lo{k}", num(r[f"{a}_lo"])); m(f"{nm}hi{k}", num(r[f"{a}_hi"]))
        m(f"gm{k}", num(r.gm_gain, sign=True)); m(f"gmlo{k}", num(r.gm_lo)); m(f"gmhi{k}", num(r.gm_hi))
        m(f"xinfo{k}", num(r.extra, sign=True)); m(f"xinfolo{k}", num(r.extra_lo)); m(f"xinfohi{k}", num(r.extra_hi))
        m(f"xinfotwlo{k}", num(r.extra_tw_lo)); m(f"xinfotwhi{k}", num(r.extra_tw_hi)); m(f"tostx{k}", num(r.extra_equiv_margin, 1))
        m(f"cpshare{k}", num(min(100 * r.gm_gain / r.lightgbm_gain, 100), 0))
    sh = (100 * C.gm_gain / C.lightgbm_gain).clip(upper=100); m("cpsharemin", num(sh.min(), 0)); m("cpsharemax", num(sh.max(), 0))
    Hc = pd.read_csv(ROOT / "experiments" / "cross_population_hetero.csv")
    for pop, k in [("Form ADV hedge funds", "A"), ("hand-picked hedge funds", "M"), ("long-only managers", "L"), ("N-PORT funds", "N"), ("N-PORT fund families", "F")]:
        h = Hc[Hc.population == pop].set_index("measure")
        for meas, nm in [("persistence: gain over majority", "prs"), ("persistence: gain over mechanics G(M)", "prsmech"),
                         ("persistence: log-loss gain over training frequencies", "prsll"), ("persistence: gain over majority, partial (baseline acc, entropy)", "prspart")]:
            r = h.loc[meas]; m(f"{nm}{k}", num(r.value, 2)); m(f"{nm}lo{k}", num(r.lo, 2)); m(f"{nm}hi{k}", num(r.hi, 2))


def ladder_numbers():
    """2026-12-17 (R): identical-learner ladder is the single source for LightGBM quantities (overrides cross_population)."""
    L = pd.read_csv(ROOT / "experiments" / "ladder.csv"); L = L[L.window == "main"]
    keys = [("Form ADV hedge funds", "A"), ("hand-picked hedge funds", "M"), ("long-only managers", "L"), ("N-PORT funds", "N"), ("N-PORT fund families", "F")]
    ext = []
    for pop, k in keys:
        d = L[L.population == pop].set_index("step")
        lv = lambda s: d.loc[f"level {s}", "acc"]
        m(f"cpgh{k}", num(lv("H"), sign=True)); m(f"cpgm{k}", num(lv("M"), sign=True)); m(f"cpfull{k}", num(lv("X"), sign=True))
        m(f"gm{k}", num(lv("M"), sign=True))
        r = d.loc["M - H"]; m(f"lmech{k}", num(r.acc, sign=True)); m(f"lmechlo{k}", num(r.acc_lo)); m(f"lmechhi{k}", num(r.acc_hi))
        m(f"lmechauc{k}", num(r.auc_diff, 2, sign=True))
        r = d.loc["H - ID"]; m(f"lhab{k}", num(r.acc, sign=True)); m(f"lhablo{k}", num(r.acc_lo)); m(f"lhabhi{k}", num(r.acc_hi)); m(f"lhabauc{k}", num(r.auc_diff, 2, sign=True))
        r = d.loc["X - M"]; ext.append(r.acc)
        m(f"xinfo{k}", num(r.acc, sign=True)); m(f"xinfolo{k}", num(r.acc_lo)); m(f"xinfohi{k}", num(r.acc_hi))
        m(f"xinfotwlo{k}", num(r.acc_tw_lo)); m(f"xinfotwhi{k}", num(r.acc_tw_hi)); m(f"tostx{k}", num(max(abs(r.acc_lo), abs(r.acc_hi)), 1))
        m(f"xinfoauc{k}", num(r.auc_diff, 2, sign=True))
        m(f"cpshare{k}", num(min(100 * lv("M") / lv("X"), 100), 0)); m(f"habshare{k}", num(min(100 * lv("H") / lv("X"), 100), 0))
        m(f"lvaucH{k}".replace("H", "h"), num(d.loc["level H", "auc_diff"], 2)); m(f"lvaucx{k}", num(d.loc["level X", "auc_diff"], 2))
    sh = [min(100 * L[(L.population == p) & (L.step == "level M")].acc.iloc[0] / L[(L.population == p) & (L.step == "level X")].acc.iloc[0], 100) for p, _ in keys]
    hs = [min(100 * L[(L.population == p) & (L.step == "level H")].acc.iloc[0] / L[(L.population == p) & (L.step == "level X")].acc.iloc[0], 100) for p, _ in keys]
    m("cpsharemin", num(min(sh), 0)); m("cpsharemax", num(max(sh), 0)); m("habsharemin", num(min(hs), 0)); m("habsharemax", num(max(hs), 0))
    P = pd.read_csv(ROOT / "experiments" / "ladder_persistence.csv").set_index("population")
    for pop, k in keys + [("pooled (within-population ranks)", "P")]:
        r = P.loc[pop]; m(f"pdrop{k}", num(r["drop"], 2)); m(f"pdroplo{k}", num(r.lo, 2)); m(f"pdrophi{k}", num(r.hi, 2))
        m(f"prsmech{k}", num(r.rho_mech, 2))
    m("prspool", num(P.loc["pooled (within-population ranks)", "rho_maj"], 2))
    Q = pd.read_csv(ROOT / "experiments" / "ladder_rankprob.csv").set_index("window")
    for w, k in [("main", "main"), ("identical", "same")]:
        for c, nm in [("lo_last_raw", "rplast"), ("lo_first_gain", "rpfirst"), ("both", "rpboth")]:
            m(f"{nm}{k}", num(100 * Q.loc[w, c], 0))
    K = pd.read_csv(ROOT / "experiments" / "ladder_ranks.csv")
    lo = K[K.population == "long-only managers"].set_index("window")
    m("lorawsame", num(lo.loc["identical", "raw_acc"])); m("logainsame", num(lo.loc["identical", "gain_maj"], sign=True))
    m("lollrankmain", str(int(lo.loc["main", "rank_ll_gain"])))


def nested_numbers():
    """2026-12-17 (NX): properly nested G(M+X) vs G(M); 'Full' in Table crosspop and 'other features add' come from here."""
    N = pd.read_csv(ROOT / "experiments" / "ladder_nested.csv").set_index("population")
    L = pd.read_csv(ROOT / "experiments" / "ladder.csv"); L = L[L.window == "main"]
    keys = [("Form ADV hedge funds", "A"), ("hand-picked hedge funds", "M"), ("long-only managers", "L"), ("N-PORT funds", "N"), ("N-PORT fund families", "F")]
    sh, hs = [], []
    for pop, k in keys:
        r = N.loc[pop]
        m(f"cpgm{k}", num(r.gm, sign=True)); m(f"gm{k}", num(r.gm, sign=True)); m(f"cpfull{k}", num(r.gmx, sign=True))
        m(f"xinfo{k}", num(r.extra, sign=True)); m(f"xinfolo{k}", num(r.lo)); m(f"xinfohi{k}", num(r.hi))
        m(f"xinfotwlo{k}", num(r.tw_lo)); m(f"xinfotwhi{k}", num(r.tw_hi)); m(f"tostx{k}", num(max(abs(r.lo), abs(r.hi)), 1))
        m(f"xinfoauc{k}", num(r.auc, 2, sign=True)); m(f"xinfoll{k}", num(r.ll, 3, sign=True))
        h = L[(L.population == pop) & (L.step == "level H")].acc.iloc[0]
        sh.append(min(100 * r.gm / r.gmx, 100)); hs.append(min(100 * h / r.gmx, 100))
    m("cpsharemin", num(min(sh), 0)); m("habsharemin", num(min(hs), 0))
    j = int(np.argmin(hs)); pj = keys[j][0]; hj = L[(L.population == pj) & (L.step == "level H")].acc.iloc[0]
    m("habminpop", {"Form ADV hedge funds": "Form ADV hedge funds", "hand-picked hedge funds": "hand-picked hedge funds", "long-only managers": "long-only managers", "N-PORT funds": "N-PORT funds", "N-PORT fund families": "fund families"}[pj])
    m("habminnum", num(hj, 2)); m("habminden", num(N.loc[pj, "gmx"], 2))
    Hc = pd.read_csv(ROOT / "experiments" / "habshare_ci.csv").set_index("population")  # R13a fund-bootstrap CI of H/X
    m("habsharelo", num(100 * Hc.loc[pj, "lo"], 0)); m("habsharehi", num(min(100 * Hc.loc[pj, "hi"], 100), 0))
    m("habshareothlo", num(100 * Hc.drop(pj).lo.min(), 0))
    m("habsharetwlo", num(100 * Hc.loc[pj, "tw_lo"], 0)); m("habsharetwhi", num(100 * Hc.loc[pj, "tw_hi"], 0))
    Ps = pd.read_csv(ROOT / "experiments" / "persistence.csv").query("population == 'pooled'").set_index("measure")  # R14 matched-length shared baseline
    m("prsmatchlo", num(min(Ps.loc[["shared matched-length baseline (later window)", "shared matched-length baseline (earlier window)"], "value"]), 2))
    m("prsmatchhi", num(max(Ps.loc[["shared matched-length baseline (later window)", "shared matched-length baseline (earlier window)"], "value"]), 2))
    Pd = pd.read_csv(ROOT / "experiments" / "persistence_diff.csv").set_index(["model", "measure"])  # R15a, c
    for nm, k in [("prsgapfull", ("published model", "full - disjoint")), ("prsgapmatch", ("published model", "matched - disjoint")), ("prsbest", ("published model", "best")),
                  ("prssepsh", ("separate models", "full")), ("prssepdis", ("separate models", "disjoint")), ("prshalfdis", ("one half-window model", "disjoint"))]:
        r = Pd.loc[k]; m(nm, num(r.value, 2)); m(nm + "lo", num(r.lo, 2)); m(nm + "hi", num(r.hi, 2))
    Sl = pd.read_csv(ROOT / "experiments" / "seed_ladder.csv")  # R17: LightGBM seeds
    g = Sl[Sl.population == "hand-picked hedge funds"]; assert Sl.ratio.min() == g.ratio.min()
    m("habseedlo", num(g.ratio.min(), 0)); m("habseedhi", num(g.ratio.max(), 0)); m("habseedn", str(len(g))); m("habseedavg", num(100 * g.H.mean() / g.X.mean(), 0))
    for k, pn in [("A", "Form ADV hedge funds"), ("M", "hand-picked hedge funds"), ("L", "long-only managers"), ("N", "N-PORT funds"), ("F", "N-PORT fund families")]:
        g = Sl[Sl.population == pn]; m(f"habseedlo{k}", num(g.ratio.min(), 0)); m(f"habseedhi{k}", num(g.ratio.max(), 0)); m(f"mechseedlo{k}", num((g.M - g.H).min(), sign=True)); m(f"mechseedhi{k}", num((g.M - g.H).max(), sign=True))
    Pa = pd.read_parquet(ROOT / "data" / "processed_adv" / "rq1_test_preds.parquet"); Pa["d"] = (Pa.pred_lightgbm == Pa.y).astype(int) - (Pa.pred_majority == Pa.y).astype(int)
    qa = Pa.groupby(["period", "fund"]).d.mean().groupby("period").mean(); m("dmposA", str(int((qa > 0).sum())))
    Nn = pd.read_csv(ROOT / "experiments" / "ladder_nested.csv").set_index("population").loc["hand-picked hedge funds"]
    m("xaucM", num(Nn.auc, 3, sign=True)); m("xaucloM", num(Nn.auc_lo, 3)); m("xauchiM", num(Nn.auc_hi, 3))
    Ga = pd.read_csv(ROOT / "experiments_adv" / "lstm_ladder_full.csv").set_index("fund"); Gm = pd.read_csv(ROOT / "experiments" / "lstm_ladder_full.csv").set_index("fund")
    m("lsaccA", num(100 * Ga.mean(axis=1).mean())); m("lsaccM", num(100 * Gm.mean(axis=1).mean()))
    Px = pd.read_csv(ROOT / "experiments" / "persistence_cross.csv", keep_default_na=False, na_values=[""]).set_index(["kind", "cell"])  # R18a
    for nm, k in [("pxboth", ("estimate", "shared both")), ("pxbase", ("estimate", "separate baselines")), ("pxmod", ("estimate", "separate models")), ("pxnone", ("estimate", "nothing shared")), ("pxcross", ("estimate", "crossed")),
                  ("pxdrop", ("estimate", "shared both - nothing shared")), ("pxnullboth", ("null", "shared both")), ("pxnullnone", ("null", "nothing shared")), ("pxsplit", ("split range", "nothing shared")), ("pxnof", ("no families", "nothing shared"))]:
        r = Px.loc[k]; m(nm, num(r.value, 2)); m(nm + "lo", num(r.lo, 2)); m(nm + "hi", num(r.hi, 2))
    pp = Px.loc["population"].value; m("pxpopmin", num(pp.min(), 2)); m("pxpopmax", num(pp.max(), 2)); m("pxn", str(int(Px.loc[("estimate", "nothing shared"), "funds"])))
    m("pxcut", num(100 * Px.loc[("estimate", "shared both - nothing shared"), "value"] / Px.loc[("estimate", "shared both"), "value"], 0))
    Fa = pd.read_csv(ROOT / "experiments" / "persistence_diff_funds.csv"); rkf = lambda v: v.groupby(Fa.population).rank(pct=True)  # R15c pairings
    for nm, m1, m2, b1, b2 in [("pxoldab", "pA1", "pB2", "w11", "w22"), ("pxoldabx", "pA1", "pB2", "w21", "w12"), ("pxoldba", "pB1", "pA2", "w11", "w22"), ("pxoldbax", "pB1", "pA2", "w21", "w12")]:
        m(nm, num(np.corrcoef(rkf(Fa[m1] - Fa[b1]), rkf(Fa[m2] - Fa[b2]))[0, 1], 2))
    Mt = pd.read_csv(ROOT / "experiments" / "fm_matched.csv").set_index("sample")  # R18b
    for k, sm in [("A", "Form ADV"), ("M", "hand-picked")]:
        r = Mt.loc[sm]; m("fmmatch" + k, num(r.lgbmH_minus_chronos)); m("fmmatchlo" + k, num(r.lo)); m("fmmatchhi" + k, num(r.hi))
    r = pd.read_csv(ROOT / "experiments_adv" / "framework_baselines.csv").set_index("model").loc["L4 + realized direction (diagnostic)"]
    m("dirinc", num(r.diff_vs_main, sign=True)); m("dirinclo", num(r.diff_lo2)); m("dirinchi", num(r.diff_hi2))
    for nm, k in [("nofgap", ("published model, no families", "full - disjoint")), ("nofsep", ("separate models, no families", "disjoint"))]:  # R16
        r = Pd.loc[k]; m(nm, num(r.value, 2)); m(nm + "lo", num(r.lo, 2)); m(nm + "hi", num(r.hi, 2))
    Ll = pd.read_csv(ROOT / "experiments" / "lstm_ladder.csv").set_index(["sample", "measure"])  # R16a
    for k, smp in [("A", "Form ADV"), ("M", "hand-picked")]:
        for nm, meas in [("lsfull", "full gain"), ("lshab", "H3 gain"), ("lsextra", "full - H3"), ("lslgb", "full - lgb")]:
            r = Ll.loc[(smp, meas)]; m(nm + k, num(r.value)); m(nm + "lo" + k, num(r.lo)); m(nm + "hi" + k, num(r.hi))
    Pc = pd.read_csv(ROOT / "experiments" / "persistence_calib.csv").set_index(["rho", "measure"])  # R15b
    m("calnulldis", num(Pc.loc[(0.0, "disjoint"), "mean"], 2)); m("calnulldislo", num(Pc.loc[(0.0, "disjoint"), "lo"], 2)); m("calnulldishi", num(Pc.loc[(0.0, "disjoint"), "hi"], 2))
    m("calthree", num(Pc.loc[(0.3, "disjoint"), "mean"], 2)); m("calthreelo", num(Pc.loc[(0.3, "disjoint"), "lo"], 2)); m("calthreehi", num(Pc.loc[(0.3, "disjoint"), "hi"], 2))
    m("calnullsh", num(Pc.loc[(0.0, "full"), "mean"], 2)); m("calnullmatch", num(Pc.loc[(0.0, "matched"), "mean"], 2))
    for nm, k in [("calgapfull", "full - disjoint"), ("calgapmatch", "matched - disjoint")]:
        v = Pc.xs(k, level="measure")["mean"]; m(nm + "lo", num(v.min(), 2)); m(nm + "hi", num(v.max(), 2))
    Fp = pd.read_csv(ROOT / "experiments_adv" / "fm_paired.csv").iloc[0]  # R15d
    m("fmadvdiff", num(Fp.lgbm_minus_chronos)); m("fmadvdifflo", num(Fp.lo)); m("fmadvdiffhi", num(Fp.hi))
    Sa = pd.read_csv(ROOT / "experiments_adv" / "shapley.csv").set_index("group")  # R15e
    for nm, k in [("lag", "lagged actions"), ("wra", "weight, rank, age"), ("stock", "stock characteristics"), ("tot", "total (L1 -> all)")]:
        r = Sa.loc[k]; m(f"shacc{nm}", num(r.shap_acc_pts, 1, sign=True)); m(f"shacc{nm}lo", num(r.acc_lo)); m(f"shacc{nm}hi", num(r.acc_hi))
        m(f"shauc{nm}", num(r.shap_auc, 3, sign=True)); m(f"shauc{nm}lo", num(r.auc_lo, 3)); m(f"shauc{nm}hi", num(r.auc_hi, 3))
    Pw = pd.read_csv(ROOT / "experiments" / "rq3_power.csv").set_index(["test", "spread"])
    r = Pw.loc[("adv sample", "sells")]; m("tradeciloAs", num(r.ci_low, 2)); m("tradecihiAs", num(r.ci_high, 2))
    oth = Pw.loc[[(t, s) for t in ["main sample", "adv sample", "longonly sample"] for s in ["sells", "buys"] if (t, s) != ("adv sample", "sells")]]
    m("tradecihioth", num(oth.ci_high.max(), 2)); assert oth.ci_high.max() < 0.32 < r.ci_high
    Sm = pd.read_csv(ROOT / "experiments" / "prs_sim.csv").set_index(["true_rho", "estimator"])["mean"]  # R14a simulation
    m("simnulldis", num(Sm[(0.0, "disjoint")], 2)); m("simnullsh", num(Sm[(0.0, "shared_matched")], 2))
    m("simsixdis", num(Sm[(0.6, "disjoint")], 2)); m("simsixsh", num(Sm[(0.6, "shared_long")], 2))
    C = pd.read_csv(ROOT / "experiments" / "cross_population.csv").set_index("population")
    nacc = {pop: C.loc[pop, "majority_acc"] + N.loc[pop, "gmx"] for pop, _ in keys}
    order = sorted(nacc, key=nacc.get)
    m("nestaccL", num(nacc["long-only managers"])); m("nestaccF", num(nacc["N-PORT fund families"]))
    m("nestrankL", ["fifth", "fourth", "third", "second", "first"][order.index("long-only managers")])


def persistence_numbers():
    """2026-12-17 (P2): single source for persistence and ranking sensitivity."""
    P = pd.read_csv(ROOT / "experiments" / "persistence.csv")
    keys = [("Form ADV hedge funds", "A"), ("hand-picked hedge funds", "M"), ("long-only managers", "L"), ("N-PORT funds", "N"), ("N-PORT fund families", "F"), ("pooled", "P")]
    for pop, k in keys:
        d = P[P.population == pop].set_index("measure")
        for meas, nm in [("gain over training majority", "prs"), ("gain over independent baselines", "prsind"), ("gain over mechanics G(M)", "prsmech"), ("drop (a) - (c)", "pdrop"), ("disjoint pretest baselines, forward", "prsdis"), ("disjoint pretest baselines, swapped", "prsdisw")]:
            r = d.loc[meas]; m(f"{nm}{k}", num(r.value, 2)); m(f"{nm}lo{k}", num(r.lo, 2)); m(f"{nm}hi{k}", num(r.hi, 2))
    ind = P[(P.measure == "gain over independent baselines") & (P.population != "pooled")]
    m("prsindmin", num(ind.value.min(), 2)); m("prsindmax", num(ind.value.max(), 2)); m("prsindsig", str(int((ind.lo > 0).sum())))
    dis = P[(P.measure == "disjoint pretest baselines, forward") & (P.population != "pooled")]
    m("prsdismin", num(dis.value.min(), 2)); m("prsdismax", num(dis.value.max(), 2)); m("prsdissig", str(int((dis.lo > 0).sum())))
    pa = P[(P.population == "pooled")].set_index("measure").value
    m("prsinfl", num(100 * (1 - pa["disjoint pretest baselines, forward"] / pa["gain over training majority"]), 0))
    K = pd.read_csv(ROOT / "experiments" / "persistence_ranks.csv", index_col=0)
    sp = K.loc["SPEARMAN raw vs gain"]; m("rkrhopub", num(sp.raw_pub, 2)); m("rkrhonest", num(sp.raw_nest, 2))
    m("loshiftpub", str(int(K.loc["long-only managers", "shift_pub"]))); m("loshiftnest", str(int(K.loc["long-only managers", "shift_nest"])))


def ontime_all_numbers():
    """2026-12-18 (E2d): every Form ADV input from on-time 13F reports only."""
    E = ROOT / "experiments"
    r = pd.read_csv(E / "ontime_all.csv").iloc[1]
    m("otallgain", num(r.gain, 1, sign=True)); m("otallgainlo", num(r.lo, 1)); m("otallgainhi", num(r.hi, 1))
    L = pd.read_csv(E / "ontime_ladder.csv").set_index("population").loc["advotpit"]
    m("otgm", num(L.gm, 1, sign=True)); m("otxinfo", num(L.extra, 1, sign=True)); m("otxinfolo", num(L.lo, 1)); m("otxinfohi", num(L.hi, 1)); m("otxinfotwlo", num(L.tw_lo, 1)); m("otxinfotwhi", num(L.tw_hi, 1))


def r9_numbers():
    """2026-12-17 (R9): dependence, strict availability, mechanisms, Brazil."""
    E = ROOT / "experiments"
    D = pd.read_csv(E / "dependence_persistence.csv")
    pick = lambda samp, boot, meas: D[(D["sample"].str.startswith(samp)) & (D.bootstrap == boot) & (D.measure == meas)].iloc[0]
    for key, samp in [("dedup", "each manager"), ("nofam", "families dropped")]:
        for mk, meas in [("dis", "disjoint pre-test baselines, forward"), ("mech", "beyond mechanics G(M)")]:
            r = pick(samp, "manager", meas); m(f"prs{mk}{key}", num(r.value, 2)); m(f"prs{mk}{key}lo", num(r.lo, 2)); m(f"prs{mk}{key}hi", num(r.hi, 2))
    r = pick("all funds", "manager", "disjoint pre-test baselines, forward"); m("prsdismgrlo", num(r.lo, 2)); m("prsdismgrhi", num(r.hi, 2))
    m("dedupmgr", str(int(pick("each manager", "manager", "shared training baseline").managers)))
    G = pd.read_csv(E / "dependence_gain.csv"); m("depwidthmax", num(G.width_ratio.max(), 2)); m("depwidthmin", num(G.width_ratio.min(), 2))
    S = pd.read_csv(E / "nport_strict.csv").set_index("sample")
    m("npstrict", num(S.loc["strict", "gain"], sign=True)); m("npstrictlo", num(S.loc["strict", "lo"])); m("npstricthi", num(S.loc["strict", "hi"]))
    m("npstrictdrop", num(100 * S.loc["strict", "dropped_share"])); 
    O = pd.read_csv(E / "ontime_universe.csv").set_index("sample")
    m("otover", num(100 * O.overlap_mean.iloc[0])); m("otovermin", num(100 * O.overlap_min.iloc[0]))
    r = O.loc["on-time universe only"]; m("otgain", num(r.gain, sign=True)); m("otgainlo", num(r.lo)); m("otgainhi", num(r.hi))
    A = pd.read_csv(E / "nport_amend.csv"); m("npamend", num(100 * A.amended.mean()))
    R = pd.read_csv(E / "mech_regimes.csv")
    keys = [("Form ADV hedge funds", "A"), ("hand-picked hedge funds", "M"), ("long-only managers", "L"), ("N-PORT funds", "N"), ("N-PORT fund families", "F")]
    for pop, k in keys:
        for t in ["low", "high"]:
            r = R[(R.population == pop) & (R.tercile == t) & (R.model == "X")].iloc[0]
            m(f"flow{t}{k}", num(r.gain, sign=True)); m(f"flow{t}lo{k}", num(r.lo)); m(f"flow{t}hi{k}", num(r.hi))
            r = R[(R.population == pop) & (R.tercile == t) & (R.model == "mechanics")].iloc[0]; m(f"flowmech{t}{k}", num(r.gain, sign=True))
            r = R[(R.population == pop) & (R.tercile == t) & (R.model == "own-position history")].iloc[0]; m(f"flowhab{t}{k}", num(r.gain, sign=True))
    RB = pd.read_csv(E / "mech_rebalance.csv")
    m("againstmin", num(100 * RB.share_trades_against_drift.min(), 0)); m("againstmax", num(100 * RB.share_trades_against_drift.max(), 0))
    hd = RB[RB.subset.str.startswith("high")].set_index("population"); ot = RB[RB.subset.str.startswith("other")].set_index("population")
    m("rebhiA", num(hd.loc["Form ADV hedge funds", "mech_increment"], sign=True)); m("rebotA", num(ot.loc["Form ADV hedge funds", "mech_increment"], sign=True))
    C = pd.read_csv(E / "mech_crossfund.csv", index_col=0)
    for nm, row in [("cfturn", "turnover_z"), ("cfflow", "flow_vol_z"), ("cfact", "active_share_z"), ("cfconc", "concentration_z")]:
        m(nm, num(C.loc[row, "coef"], sign=True)); m(nm + "lo", num(C.loc[row, "lo"])); m(nm + "hi", num(C.loc[row, "hi"]))
    m("cffunds", str(int(C.funds.iloc[0])))
    B = pd.read_csv(E / "brazil.csv").set_index("population")
    for k, pop in [("E", "Brazil equity"), ("H", "Brazil hedge")]:
        r = B.loc[pop]; m(f"brgain{k}", num(r.gain_X, sign=True)); m(f"brgainlo{k}", num(r.gain_X_mlo)); m(f"brgainhi{k}", num(r.gain_X_mhi))
        m(f"brhab{k}", num(r.gain_H, sign=True)); m(f"brauc{k}", num(r.within_auc, 2)); m(f"brfunds{k}", str(int(r.funds))); m(f"brmgr{k}", str(int(r.managers)))
        m(f"brmaj{k}", num(r.acc_majority)); m(f"brprsn{k}", str(int(r.prs_funds)))


def write():
    TAB.mkdir(exist_ok=True)
    # Macros a section could not recompute (its inputs were not rebuilt) keep their earlier value.
    old = {}
    if (PAPER / "numbers.tex").exists():
        import re
        for line in (PAPER / "numbers.tex").read_text().splitlines():
            mm = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line)
            if mm:
                old[mm.group(1)] = mm.group(2)
    kept = sorted(set(old) - set(macros))
    for k in kept:
        macros[k] = old[k]
    if kept:
        print(f"kept {len(kept)} earlier macros: {' '.join(kept)}")
    out = ["% Generated by src/make_numbers.py from the result files. Do not edit by hand."]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (PAPER / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"wrote {len(macros)} macros and {len(list(TAB.glob('*.tex')))} tables")


def audit_numbers():  # R19: src/audit_checks.py, src/baseline_ties.py
    pops = [("A", "Form ADV hedge funds"), ("M", "hand-picked hedge funds"), ("L", "long-only managers"), ("N", "N-PORT funds"), ("F", "N-PORT fund families")]
    A = pd.read_csv(ROOT / "experiments" / "audit_checks.csv").set_index(["population", "check", "measure"])
    T = pd.read_csv(ROOT / "experiments" / "baseline_ties.csv").set_index(["population", "check", "measure"])
    def ci(nm, r, d=1, block=False):
        m(nm, num(r.value, d)); m(nm + "lo", num(r.block_lo if block else r.lo, d)); m(nm + "hi", num(r.block_hi if block else r.hi, d))
    tie = "no near-tied baselines (<5 points)"; fix = "no events, baseline from all training rows"
    for k, p in pops:
        ci("noev" + k, A.loc[(p, "no events", "X")]); ci("noevr" + k, A.loc[(p, "no events", "H/X")], 0)
        ci("blk" + k, A.loc[(p, "all", "X")], 1, True)
        r = A.loc[(p, "all", "NOV - X")]; m("nov" + k, num(r.value, sign=True)); m(f"nov{k}lo", num(r.lo)); m(f"nov{k}hi", num(r.hi))
        ci("tie" + k, T.loc[(p, tie, "X")]); ci("tier" + k, T.loc[(p, tie, "H/X")], 0); m("tien" + k, str(int(T.loc[(p, "near-tied funds", "n")].value)))
    fl = [A.loc[(p, "flag share of test rows %", "event")].value for _, p in pops]; m("evmin", num(min(fl))); m("evmax", num(max(fl)))
    for nm, c in [("a", "0.5"), ("b", "0.75"), ("c", "0.9")]:
        r = A.loc[("Form ADV hedge funds", f"purity>={c}", "X")]; ci("pur" + nm, r); m(f"pur{nm}n", str(int(r.funds))); ci(f"pur{nm}r", A.loc[("Form ADV hedge funds", f"purity>={c}", "H/X")], 0)
    oth = [p for _, p in pops if p != "hand-picked hedge funds"]
    for nm, D, c in [("allr", A, "all"), ("noevr", A, "no events"), ("tier", T, tie)]:
        v = [D.loc[(p, c, "H/X")].value for p in oth]; m(nm + "min", num(min(v), 0)); m(nm + "max", num(max(v), 0))
    ci("fixr", T.loc[("hand-picked hedge funds", fix, "H/X")], 0)
    ci("notop", T.loc[("hand-picked hedge funds", "without the fund with the largest gain", "X")]); ci("notopr", T.loc[("hand-picked hedge funds", "without the fund with the largest gain", "H/X")], 0)


def weighting_numbers():  # R20: src/audit_holes.py, src/pooled_ladder.py
    pops = [("A", "Form ADV hedge funds"), ("M", "hand-picked hedge funds"), ("L", "long-only managers"), ("N", "N-PORT funds"), ("F", "N-PORT fund families")]
    W = pd.read_csv(ROOT / "experiments" / "pooled_ladder.csv"); W7 = W[(W.seed == 7) & (W.weighting == "row-pooled")].set_index(["population", "measure"])
    Hg = pd.read_csv(ROOT / "experiments" / "audit_holes_gain.csv").set_index(["population", "check"])
    def ci(nm, r, d=1, sign=False):
        m(nm, num(r.value, d, sign=sign)); m(nm + "lo", num(r.lo, d)); m(nm + "hi", num(r.hi, d))
    for k, p in pops:
        for nm, c in [("pwh", "H"), ("pwm", "M - H"), ("pwx", "X - M"), ("pwf", "X"), ("pwp", "H+position")]: ci(nm + k, W7.loc[(p, c)], 1, True)
        ci("pwr" + k, W7.loc[(p, "H/X %")], 0)
        for nm, c in [("hlall", "all"), ("hltop", "without largest gain"), ("hltrim", "trimmed 10%"), ("hlpool", "row-pooled gain")]: ci(nm + k, Hg.loc[(p, c)], 1, True)
        m("hlup" + k, num(Hg.loc[(p, "% funds gaining")].value, 0)); m("hldown" + k, num(Hg.loc[(p, "% funds losing")].value, 0))
        m("hlrows" + k, str(int(Hg.loc[(p, "rows of largest-gain fund")].value))); m("hlmax" + k, num(Hg.loc[(p, "largest gain")].value, sign=True))
        m("pwten" + k, num(W7.loc[(p, "H")].top10_rows_pct, 0))
    s = W[(W.weighting == "row-pooled") & (W.measure == "H/X %") & W.population.isin([pops[0][1], pops[1][1]])].value; m("pwseedlo", num(s.min(), 0)); m("pwseedhi", num(s.max(), 0))
    s = W[(W.weighting == "row-pooled") & (W.measure == "H/X %") & ~W.population.isin([pops[0][1], pops[1][1]])].value; m("pwothmin", num(s.min(), 0))
    Q = pd.read_csv(ROOT / "experiments" / "audit_holes_persistence.csv").set_index("measure"); r = Q.loc["controlling for action mix"]; ci("pmix", r, 2)
    m("pmixnull", num(r.null, 2)); m("pmixnulllo", num(r.null_lo, 2)); m("pmixnullhi", num(r.null_hi, 2)); r = Q.loc["raw"]; m("prawnull", num(r.null, 2)); m("prawnulllo", num(r.null_lo, 2)); m("prawnullhi", num(r.null_hi, 2))
    K = pd.read_csv(ROOT / "experiments" / "locked_2026-09-30.csv"); K = K[K.weighting == "row-pooled"].set_index(["population", "measure"])  # R21
    for k, p in pops[:2]: ci("lkm" + k, K.loc[(p, "M - H")], 1, True); ci("lkh" + k, K.loc[(p, "H")], 1, True); ci("lkf" + k, K.loc[(p, "X")], 1, True); m("lkr" + k, num(K.loc[(p, "H/X %")].value, 0))
    m("mixrho", num(Q.loc["persistence of action mix itself"].value, 2))


def main():
    TAB.mkdir(exist_ok=True)
    for f in [sample_stats, rq1, samples_table, robust_table, style_table, rq2_table, rq3, rq3_main, mechanism,
              data_quality, u2000, fm_probe, hetero, news_cov, decomposition, within_spread, eq_matched, long_history, within_auc, balanced_acc, crowding, aggregation, exante, new_tests, dgtw, lstm_seeds, fm_longhist, fundid_ablation, thr_calib, book_context, e2e_adv, rq3_long, late_check, selection_test, e2e_rand, decomp_table, conc_match, fm_paired, roadmap, framework_table, rq3_ci, shapley_rq3ho, replication, scaling_labels, dollar_weighted, lsv, lstm_sweep, rank_split, who_departs, fm_e2e, survivors, val_sens, f1_numbers, lstm_ci, controls, extras, dm_numbers, weak_numbers, firm_numbers, big_yearly_numbers,
              llm_numbers, new_checks, review8, ladder_numbers, nested_numbers, persistence_numbers, r9_numbers, ontime_all_numbers, audit_numbers, weighting_numbers]:
        try:
            f()
        except Exception as e:  # missing inputs: keep that section's earlier macros and tables
            print(f"SECTION {f.__name__} FAILED ({type(e).__name__}: {e}); keeping earlier values")
    write()


if __name__ == "__main__":
    main()
