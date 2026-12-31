"""Daily liquid-stock panel. Wide matrices (dates x permno): total return incl. delisting, dollar volume, price.

Universe U[m]: at each month end m, common stocks (shrcd 10/11, NYSE/AMEX/NASDAQ), one share class per permco
(largest cap), price >= $5, >= 200 valid returns in the prior 252 days, ranked by mean $volume over the prior 63
days; the top `n` are eligible for every day of month m+1. Uses data <= m only. Sealed years refused by the loader.
"""
import numpy as np
import pandas as pd

from ..edge import data, panel, seal

OUT = seal.ROOT / "data" / "v2" / "novel"


def build(seg="late", years=range(1997, 2025)):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["permno", "permco", "date", "prc", "ret", "vol", "shrout", "shrcd", "exchcd"]
    parts = []
    for y in years:
        d = data.crsp_daily(y, y, cols=cols)
        d = d[d["shrcd"].isin([10, 11]) & d["exchcd"].isin([1, 2, 3])]
        d = d.assign(prc=d["prc"].abs())
        parts.append(d[["permno", "permco", "date", "prc", "ret", "vol", "shrout"]])
    d = pd.concat(parts, ignore_index=True)
    dl = pd.concat([pd.read_parquet(data.CRSP_DIR / f) for f in panel.DELIST[seg]]).drop_duplicates(["permno", "dlstdt"])
    miss = dl["dlret"].isna() & dl["dlstcd"].between(500, 599)
    dl.loc[miss, "dlret"] = -0.30
    dl = dl.dropna(subset=["dlret"]).groupby(["permno", "dlstdt"])["dlret"].first()
    key = pd.MultiIndex.from_arrays([d["permno"], d["date"]])
    dlr = dl.reindex(key).values
    r = d["ret"].values.astype(float)
    d["ret"] = np.where(np.isnan(dlr), r, (1 + np.nan_to_num(r)) * (1 + dlr) - 1)
    d["dv"] = d["prc"] * d["vol"]
    d["me"] = d["prc"] * d["shrout"]
    R = d.pivot_table(index="date", columns="permno", values="ret", aggfunc="first").astype("float32")
    DV = d.pivot_table(index="date", columns="permno", values="dv", aggfunc="first").astype("float32")
    P = d.pivot_table(index="date", columns="permno", values="prc", aggfunc="first").astype("float32")
    ME = d.pivot_table(index="date", columns="permno", values="me", aggfunc="first").astype("float32")
    PC = d.groupby("permno")["permco"].last()
    for k, v in dict(R=R, DV=DV, P=P, ME=ME).items():
        v.columns = v.columns.astype(str)
        v.to_parquet(OUT / f"{k}_{seg}.parquet")
    PC.index = PC.index.astype(str)
    PC.to_frame().to_parquet(OUT / f"permco_{seg}.parquet")


def load(seg="late"):
    out = {k: pd.read_parquet(OUT / f"{k}_{seg}.parquet") for k in ("R", "DV", "P", "ME")}
    if not seal.is_open():
        out = {k: seal.drop(v) for k, v in out.items()}
    out["permco"] = pd.read_parquet(OUT / f"permco_{seg}.parquet")["permco"]
    return out


def universe(D, n=1000, min_obs=200):
    """Boolean frame (dates x permno): eligible on day t if in the top-n list formed at the previous month end."""
    R, DV, P, ME = D["R"], D["DV"], D["P"], D["ME"]
    ends = R.index.to_series().groupby(R.index.to_period("M")).max()
    dv63 = DV.rolling(63, min_periods=40).mean()
    nobs = R.notna().rolling(252, min_periods=1).sum()
    pc = D["permco"].reindex(R.columns)
    rows = {}
    for m_end in ends.values:
        ok = (P.loc[m_end] >= 5) & (nobs.loc[m_end] >= min_obs) & dv63.loc[m_end].notna()
        s = dv63.loc[m_end][ok]
        # one class per company: keep the largest market cap within permco
        me = ME.loc[m_end].reindex(s.index)
        keep = me.groupby(pc.reindex(s.index).values).idxmax().dropna().values
        rows[m_end] = s.reindex(keep).nlargest(n).index
    U = pd.DataFrame(False, index=R.index, columns=R.columns)
    ends_l = list(ends.values)
    for i, m_end in enumerate(ends_l[:-1]):
        nxt = R.index[(R.index > m_end) & (R.index <= ends_l[i + 1])]
        U.loc[nxt, rows[m_end]] = True
    return U


if __name__ == "__main__":
    build()
