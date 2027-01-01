"""Heat flow between volatility markets: does the gap between one index's fear and its neighbours' forecast the return of its forward volatility beyond the slope of its own curve? Eight European indices plus VIX, 2002-2012, entry one close late, index-hedged."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from vx1 import forward, A, R, O
K = pd.read_parquet(O + "cash_long.parquet").pivot_table(index="date", columns="name", values="c").reindex(R.index); N = ["ESTX50", "DAX", "CAC", "FTSE", "AEX", "SMI", "OMX", "BEL"]; C = np.log(K[N]).diff().clip(-.15, .15); G = {n: forward(n) for n in N if n in A.index.get_level_values(0)}; N = list(G)
ix = R.index; L = {t: pd.DataFrame({n: G[n][0][t] for n in N}).reindex(ix) for t in (45, 120)}; D = {t: pd.DataFrame({n: G[n][1][t] for n in N}).reindex(ix) for t in (30, 120)}; S0 = pd.DataFrame({n: G[n][2] for n in N}).reindex(ix)
vix = np.log(pd.read_parquet(O + "cboe.parquet").drop_duplicates("date").set_index("date").vixo / 100).reindex(ix).ffill(limit=3); beta = lambda y, x: (y * x).rolling(120, min_periods=60).sum() / (x * x).rolling(120, min_periods=60).sum(); H = {t: D[t] - beta(D[t], C[N]).shift(1) * C[N] for t in D}; sd = {t: H[t].rolling(120, min_periods=60).std() for t in H}
base = lambda x: x - x.rolling(250, min_periods=120).mean(); allv = S0.join(vix.rename("VIX")); gap = pd.DataFrame({n: base(S0[n] - allv.drop(columns=n).mean(axis=1)) for n in N}); gapv = S0.sub(vix, axis=0).pipe(base); slope = L[45] - S0; rv = np.log((C[N] ** 2).rolling(21).mean() * 252) / 2
F = {"slope": slope, "peer gap": gap, "gap to VIX": gapv, "level": base(S0), "peer slope": pd.DataFrame({n: slope.drop(columns=n).mean(axis=1) for n in N}), "premium": base(S0 - rv), "5-day change": S0.diff(5), "peers' 5-day change": pd.DataFrame({n: S0.drop(columns=n).diff(5).mean(axis=1) for n in N})}
F = {k: (v / v.rolling(250, min_periods=120).std()).clip(-4, 4) for k, v in F.items()}
def reg(names, t, lag=1, h=5, cols=N, span=slice(None)):
    Y = (H[t] / sd[t].shift(1)).clip(-6, 6).rolling(h).sum().shift(-(h + lag))[cols]; X = pd.concat({k: F[k][cols].stack() for k in names}, axis=1).join(Y.stack().rename("y")).dropna(); X = X.loc[span] if span != slice(None) else X; Q = np.c_[np.ones(len(X)), X[names]]; b = np.linalg.lstsq(Q, X.y, rcond=None)[0]; e = X.y.to_numpy() - Q @ b; u = pd.DataFrame(Q * e[:, None], X.index).groupby(level=0).sum().to_numpy(); V = u.T @ u
    for l in range(1, 2 * h): g = u[l:].T @ u[:-l]; V += (1 - l / (2 * h)) * (g + g.T)
    W = np.linalg.inv(Q.T @ Q); se = np.sqrt(np.diag(W @ V @ W)); return " ".join(f"{k} {c:+.2f}({c / s:+.1f})" for k, c, s in zip(names, b[1:], se[1:]))
for t in (30, 120):
    print(f"-- forward volatility {t} days out, next 5 days from one close later; coefficient per sd (t)"); [print("  ", reg(x, t)) for x in (["slope"], ["peer gap"], ["slope", "peer gap"], ["slope", "peer gap", "gap to VIX", "level"], ["slope", "peer gap", "peer slope", "premium", "5-day change", "peers' 5-day change"])]; print("   ESTX50 only:", reg(["slope", "peer gap", "gap to VIX"], t, cols=["ESTX50"]), "| DAX only:", reg(["slope", "peer gap", "gap to VIX"], t, cols=["DAX"]))
s = lambda a: a.mean() / a.std() * 252 ** .5; P = (("2003", "2004"), ("2005", "2006"), ("2007", "2008"), ("2009", "2010"), ("2011", "2012"))
def book(x, n, t=30, lag=2): g = (x[n].clip(-2, 2).shift(lag) * H[t][n] / sd[t][n].shift(lag)).clip(-10, 10)["2003":].dropna(); return f"{s(g):+.2f} [" + " ".join(f"{s(g[a:b]):+.1f}" for a, b in P) + "]"
print("books, one close late, gross Sharpe"); [print(f"  {n:7s} slope {book(-F['slope'], n)} | peer gap {book(-F['peer gap'], n)} | both {book(-F['slope'] - F['peer gap'], n)}") for n in N]
