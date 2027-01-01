"""Cross-sectional books on a panel of portfolio returns (monthly). Signals use rows <= t only."""
import numpy as np
import pandas as pd


def same_month(R, years):
    """Mean return of each asset in the same calendar month as t+1 over the previous `years` years (rows <= t)."""
    lags = [R.shift(12 * k - 1) for k in range(1, years + 1)]  # row t: return of month t+1-12k
    out = sum(l.fillna(0.0) for l in lags)
    cnt = sum(l.notna().astype(int) for l in lags)
    return (out / cnt.replace(0, np.nan)).where(cnt >= max(2, years // 2))


def mom(R, look, skip):
    """Cumulative log return over rows t-look+1-skip .. t-skip."""
    lr = np.log1p(R)
    return lr.rolling(look, min_periods=look).sum().shift(skip)


def ls_quantile(S, q):
    """Equal-weight long top-q fraction, short bottom-q fraction; $1 per leg."""
    rk = S.rank(axis=1, pct=True)
    n = S.notna().sum(1)
    lo = (rk <= q).astype(float)
    hi = (rk > 1 - q).astype(float)
    w = hi.div(hi.sum(1), axis=0) - lo.div(lo.sum(1), axis=0)
    return w.where(n >= 5, 0.0).fillna(0.0)


def ts_sign(S):
    return np.sign(S).fillna(0.0)
