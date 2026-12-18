"""Pre-specified (STATUS.md R9, E7): an independent market and reporting regime. Brazilian funds' monthly portfolio
disclosures to the CVM (CDA, block 4 = listed shares), quarter-end snapshots 2013Q1-2026Q1 (later files still omit
positions under confidentiality, so they are incomplete).

Two populations, both from the CVM register: equity funds (class "Ações") and hedge funds (class "Multimercado").
Excluded: exclusive funds, funds of funds, ANBIMA index funds. Selection on 2019-12-31 (as for N-PORT): the 300 largest
by listed-equity value among funds holding >= 15 universe stocks; no survival requirement afterwards.
Universe: each quarter's 100 largest stocks by total holdings of all funds.
Point-in-time: Brazilian funds may withhold positions for up to 90 days (longer since 2023). The forecast date for
quarter t is 90 days after quarter t-1 ends; a t-1 position is an input only if it was public by then, and the
universe uses only such positions. Labels (from the complete later data) are as in the paper.
Writes data/processed_brazil_{equity,hedge}/{holdings,labels,universe,prices}.parquet."""
import io, zipfile
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cvm"
QE, LAST, SEL, LAG = {3, 6, 9, 12}, pd.Timestamp("2026-03-31"), pd.Timestamp("2019-12-31"), 90


def blc4(z):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if "BLC_4" not in n: continue
            D = pd.read_csv(io.TextIOWrapper(zf.open(n), encoding="latin-1"), sep=";", dtype=str, on_bad_lines="skip")
            D = D.rename(columns={"CNPJ_FUNDO_CLASSE": "CNPJ_FUNDO", "TP_FUNDO_CLASSE": "TP_FUNDO"})
            D["period"] = pd.to_datetime(D.DT_COMPTC, errors="coerce")
            D = D[D.period.dt.month.isin(QE) & D.period.dt.is_month_end & (D.period <= LAST)]
            yield D[["CNPJ_FUNDO", "period", "CD_ATIVO", "TP_APLIC", "QT_POS_FINAL", "VL_MERC_POS_FINAL", "DT_CONFID_APLIC"]]


def load_all():
    H = pd.concat([D for z in sorted(RAW.glob("cda_fi_*.zip")) for D in blc4(z)])
    H = H[H.TP_APLIC.str.startswith("A", na=False) & H.CD_ATIVO.notna()]  # "Ações": listed shares
    cd = pd.to_datetime(H.DT_CONFID_APLIC, errors="coerce")
    H["public"] = cd.isna() | (cd <= H.period + pd.Timedelta(days=LAG))
    H["shares"] = pd.to_numeric(H.QT_POS_FINAL, errors="coerce"); H["value"] = pd.to_numeric(H.VL_MERC_POS_FINAL, errors="coerce")
    H = H[(H.shares > 0) & (H.value > 0)]
    return H.groupby(["CNPJ_FUNDO", "period", "CD_ATIVO"], as_index=False).agg(shares=("shares", "sum"), value=("value", "sum"), public=("public", "min"))


def main():
    H = load_all()
    print("positions not public 90 days after quarter end:", round(1 - H.public.mean(), 4), flush=True)
    U = H[H.public].groupby(["period", "CD_ATIVO"]).value.sum().reset_index()
    U["rank"] = U.groupby("period").value.rank(ascending=False, method="first"); U = U[U["rank"] <= 100]
    Uset = U.groupby("period").CD_ATIVO.apply(set)
    px = (H.assign(p=H.value / H.shares).groupby(["period", "CD_ATIVO"]).p.median().rename("px").reset_index())
    C = pd.read_csv(RAW / "cad_fi.csv", sep=";", encoding="latin-1", dtype=str).drop_duplicates("CNPJ_FUNDO", keep="last")
    base = (C.FUNDO_EXCLUSIVO != "S") & (C.FUNDO_COTAS != "S") & ~C.CLASSE_ANBIMA.fillna("").str.contains("ndice|ndex", case=False)
    for pop, cls in [("equity", "Ações"), ("hedge", "Multimercado")]:
        out = ROOT / "data" / f"processed_brazil_{pop}"; out.mkdir(exist_ok=True)
        ok = C[base & (C.CLASSE == cls)]
        S = H[(H.period == SEL) & H.CNPJ_FUNDO.isin(ok.CNPJ_FUNDO)].merge(U[U.period == SEL], on=["period", "CD_ATIVO"], suffixes=("", "_u"))
        S = S.groupby("CNPJ_FUNDO").agg(n=("CD_ATIVO", "size"), v=("value", "sum")); S = S[S.n >= 15].nlargest(300, "v")
        Hs = H[H.CNPJ_FUNDO.isin(S.index)].rename(columns={"CNPJ_FUNDO": "fund", "CD_ATIVO": "cusip"})
        Hs = Hs.merge(C[["CNPJ_FUNDO", "CPF_CNPJ_GESTOR", "GESTOR"]].rename(columns={"CNPJ_FUNDO": "fund"}), on="fund", how="left")
        Hs["cik"] = Hs.CPF_CNPJ_GESTOR.fillna(Hs.fund)
        qs = sorted(Hs.period.unique()); rows = []
        for a, b in zip(qs[:-1], qs[1:]):
            prev = Hs[(Hs.period == a) & Hs.public & Hs.cusip.isin(Uset.get(a, set()))]
            prev = prev[prev.fund.isin(set(Hs[Hs.period == b].fund))]  # fund still reports at t
            cur = Hs[Hs.period == b][["fund", "cusip", "shares"]].rename(columns={"shares": "sh1"})
            L = prev.merge(cur, on=["fund", "cusip"], how="left").fillna({"sh1": 0}); ch = L.sh1 / L.shares - 1
            L["y"] = np.where(ch <= -0.01, 0, np.where(ch >= 0.01, 2, 1)); L["prev"] = a; L["period"] = b
            rows.append(L[["fund", "cik", "cusip", "period", "prev", "y", "shares", "value"]])
        Lb = pd.concat(rows)
        Hs.to_parquet(out / "holdings.parquet", index=False); Lb.to_parquet(out / "labels.parquet", index=False)
        U.to_parquet(out / "universe.parquet", index=False); px.to_parquet(out / "prices.parquet", index=False)
        te = Lb[Lb.period > pd.Timestamp("2021-12-31")]
        print(pop, "funds", Hs.fund.nunique(), "managers", Hs.cik.nunique(), "labels", len(Lb), "test funds", te.fund.nunique(),
              "test rows", len(te), Lb.y.value_counts(normalize=True).round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main()
