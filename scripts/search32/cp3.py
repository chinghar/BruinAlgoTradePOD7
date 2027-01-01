"""Creep book, final design: stored push w = sum exp(-l/tau) x(t-l); position = clip(w / its sd, -1, 1), moved only when off by more than a band; index hedge. Rivals: own trend (raw), last-day push. Design years."""
import numpy as np, pandas as pd
src = open("scratch/cp1.py").read().split("L = 15")[0]; exec(src); s = lambda a: a.mean() / a.std() * 252 ** .5
be = {y: (D[y].rolling(250, min_periods=120).cov(idx) / idx.rolling(250, min_periods=120).var()) for y in D}
def nw(a, L=10):
    a = a.to_numpy(); u = a - a.mean(); v = (u ** 2).mean() + 2 * sum((1 - l / (L + 1)) * (u[l:] * u[:-l]).mean() for l in range(1, L + 1)); return a.mean() / np.sqrt(v / len(a))
def book(sig, cols=(2, 3, 4), band=.5, lag=0, cap=1.):
    q = (sig / sig.rolling(250, min_periods=120).std()).clip(-cap, cap).fillna(0).to_numpy(); p = np.zeros(len(q))
    for t in range(1, len(q)): p[t] = q[t] if abs(q[t] - p[t - 1]) > band else p[t - 1]
    p = pd.Series(p, D.index).shift(lag).fillna(0); g = tr = 0
    for y in cols: g = g + (p.shift(1) * (D[y] - be[y].shift(1) * idx)).fillna(0) / len(cols); h = (p * be[y]).fillna(0); tr = tr + (p.diff().abs() * 1. + .1 * h.diff().abs()).shift(1).fillna(0) / len(cols)   # index leg at a tenth of the cost
    return g["2009-03":], tr["2009-03":]
def line(nm, g, t):
    n = lambda c: g - c * t; print(f"{nm:34s} gross {s(g):+.2f} | 10bp {s(n(.001)):+.2f} (t {nw(n(.001)):+.1f}) 15bp {s(n(.0015)):+.2f} 20bp {s(n(.002)):+.2f} 30bp {s(n(.003)):+.2f} | halves@15 {s(n(.0015)[:'2010']):+.2f} {s(n(.0015)['2011':]):+.2f} | ret@15 {n(.0015).mean()*25200:+.1f}% vol {g.std()*252**.5*100:.1f}% turn {t.mean()*252:.0f}")
push = lambda tau: sum(np.exp(-l / tau) * idx.shift(l) for l in range(20))
for tau in (1, 2, 3, 5, 8): line(f"creep tau {tau}", *book(push(tau)))
for tau in (3, 5): line(f"creep tau {tau} one close later", *book(push(tau), lag=1))
for b in (.25, .75, 1.): line(f"creep tau 3 band {b}", *book(push(3), band=b))
own = D[[2, 3, 4]].mean(axis=1); line("own trend 5 days", *book(own.rolling(5).sum())); line("own trend, one close later", *book(own.rolling(5).sum(), lag=1)); line("last-day push", *book(idx))
for y in (1, 2, 3, 4, 5): line(f"creep tau 3, year {y}", *book(push(3), cols=(y,)))
g, t = book(push(3)); n = g - .0015 * t; k = pd.DataFrame({"n": n, "x": idx, "o": (lambda a: a[0] - .0015 * a[1])(book(own.rolling(5).sum()))}).dropna()
for c in (["x"], ["x", "o"]): A = np.c_[np.ones(len(k)), k[c]]; b = np.linalg.lstsq(A, k.n, rcond=None)[0]; e = k.n - A @ b + b[0]; print("alpha against", c, f"{b[0]*25200:+.1f}%/yr t {nw(e):+.1f}", np.round(b[1:], 2))
x = d[d.id == 712879]; x = x.assign(yr=x.expiration.dt.year - x.date.dt.year); print("contracts a day, years 2-4:", x[x.yr.isin([2, 3, 4])].groupby(["date"]).vol.sum()["2009":].groupby(lambda a: a.year).median().to_dict(), "worst day %.1f%% maxdd %.1f%%" % (n.min() * 100, ((n.cumsum() - n.cumsum().cummax()).min()) * 100))
