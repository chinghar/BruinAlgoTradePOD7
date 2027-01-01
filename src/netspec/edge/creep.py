"""Creep of dividend futures after pushes of the stock index, a viscoelastic law. Rules: reports_creep/PREREG.md."""
import numpy as np, pandas as pd

INDEX, STRIP, BUND, YEARS, TAU, BAND, TERMS = 504880, 712879, 762474, (2, 3, 4), 5, .5, 20


def returns(d, i):
    """Log returns contract by contract on the exchange that trades most; never across a roll."""
    x = d[d.id == i]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]).copy(); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))).clip(-.2, .2); return x


def front(d, i):
    """The nearest contract with more than five days to live."""
    x = returns(d, i); ttm = (x.expiration - x.date).dt.days; x = x[ttm.between(6, 130)].assign(ttm=ttm); return x.sort_values(["date", "ttm"]).drop_duplicates("date").set_index("date").r


def load(d):
    """Strip returns by years ahead, and index and bond futures on the same days."""
    x = returns(d, STRIP); x["yr"] = x.expiration.dt.year - x.date.dt.year; D = x.pivot_table(index="date", columns="yr", values="r")[[1, 2, 3, 4, 5]]; return D, front(d, INDEX).reindex(D.index).fillna(0), front(d, BUND).reindex(D.index).fillna(0)


def push(x, tau=TAU):
    return sum(np.exp(-l / tau) * x.shift(l) for l in range(TERMS))


def book(D, x, signal, years=YEARS, band=BAND, lag=0):
    """Gross daily return and amount traded. The signal of day t is held from the close of t (or `lag` closes later)."""
    q = (signal / signal.rolling(250, min_periods=120).std()).clip(-1, 1).fillna(0).to_numpy(); p = np.zeros(len(q))
    for t in range(1, len(q)):
        p[t] = q[t] if abs(q[t] - p[t - 1]) > band else p[t - 1]
    p = pd.Series(p, D.index).shift(lag).fillna(0); g = tr = 0; roll = pd.Series(D.index.year, D.index).diff().eq(1)
    for y in years:
        b = D[y].rolling(250, min_periods=120).cov(x) / x.rolling(250, min_periods=120).var(); g = g + (p.shift(1) * (D[y] - b.shift(1) * x)).fillna(0) / len(years)
        tr = tr + ((p.diff().abs() + .1 * (p * b).fillna(0).diff().abs()).shift(1).fillna(0) + 2 * p.abs() * roll) / len(years)
    return g, tr
