"""Cached universe (top-1000 by $volume), daily FF factors and market-residual returns.

Residual e[t,i] = r[t,i] - rf[t] - b[t-1,i] * mkt[t], with b a rolling 252-day OLS beta using data <= t-1."""
import pandas as pd

from ..edge import data, seal
from . import dpanel

OUT = dpanel.OUT


def factors_daily():
    f = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(
        data.kf("F-F_ST_Reversal_Factor_daily"))
    f.columns = [c.strip() for c in f.columns]
    return f


def build(seg="late", n=1000):
    D = dpanel.load(seg)
    U = dpanel.universe(D, n=n)
    cols = U.columns[U.any()]
    U = U[cols]
    R = D["R"][cols].astype(float)
    F = factors_daily().reindex(R.index)
    m, rf = F["Mkt-RF"], F["RF"]
    x = R.sub(rf, axis=0)
    cov = x.mul(m, axis=0).rolling(252, min_periods=120).mean() - x.rolling(252, min_periods=120).mean().mul(
        m.rolling(252, min_periods=120).mean(), axis=0)
    var = m.rolling(252, min_periods=120).var(ddof=0)
    b = cov.div(var, axis=0).shift(1)
    E = x - b.mul(m, axis=0)
    U.to_parquet(OUT / f"U_{seg}.parquet")
    R.astype("float32").to_parquet(OUT / f"Ru_{seg}.parquet")
    E.astype("float32").to_parquet(OUT / f"E_{seg}.parquet")
    D["DV"][cols].to_parquet(OUT / f"DVu_{seg}.parquet")


def load(seg="late"):
    out = {k: pd.read_parquet(OUT / f"{k}_{seg}.parquet") for k in ("U", "Ru", "E", "DVu")}
    if not seal.is_open():
        out = {k: seal.drop(v) for k, v in out.items()}
    out["F"] = factors_daily().reindex(out["Ru"].index)
    return out


if __name__ == "__main__":
    build()
