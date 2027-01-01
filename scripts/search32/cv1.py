"""Does a shock at the short end of the German curve travel to the long end? Slope Bobl-Schatz today against slope Bund-Bobl tomorrow. Volatility-weighted legs, cost of half a price step a side (x1, x2), entry at the settlement | one later, by year, to 2012. Then a walk-forward linear system on all three bonds."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): from lx6 import strip
s = lambda a: a.mean() / a.std() * 252 ** .5; P = {n: strip(i) for n, i in {"SC": 762476, "BO": 762475, "BU": 762474}.items()}; B = pd.DataFrame({n: p[0][1] for n, p in P.items()})["2007-02":]; px = pd.DataFrame({n: p[1][1] for n, p in P.items()}).reindex(B.index); C = pd.Series({"SC": .0025, "BO": .005, "BU": .005}) / px.median()
print("days", len(B), "missing", B.isna().sum().to_dict(), "zero moves", (B == 0).mean().round(3).to_dict(), "cost a side bp", (C * 1e4).round(2).to_dict(), "sd bp", (B.std() * 1e4).round(1).to_dict())
sd = B.rolling(60, min_periods=30).std().shift(1); Z = (B / sd).clip(-5, 5); lo, hi = Z.BO - Z.SC, Z.BU - Z.BO; nz = lambda x: x / x.rolling(120, min_periods=40).std().shift(1)
def book(W, lag=0, m=1):
    W = W.reindex(columns=B.columns, fill_value=0).shift(lag) / sd.shift(-1) * .002; g = (W.shift(1) * B).sum(axis=1)[W.dropna().index[0]:]; c = (W.diff().abs() * C * m).sum(axis=1).shift(1).reindex(g.index).fillna(0); return g, g - c
def leg(x, y): x = nz(x).clip(-3, 3); return pd.DataFrame({k: x * v for k, v in y.items()})
T = {"front slope -> back slope": leg(lo, {"BU": 1, "BO": -1}), "sign only": leg(np.sign(lo), {"BU": 1, "BO": -1}), "back slope -> front slope": leg(hi, {"BO": 1, "SC": -1}), "front slope -> itself": leg(lo, {"BO": 1, "SC": -1}), "back slope -> itself": leg(hi, {"BU": 1, "BO": -1}), "front slope -> Bund alone": leg(lo, {"BU": 1}), "front slope -> Bobl alone": leg(lo, {"BO": 1})}
for k, W in T.items():
    a, n = book(W); b, nb = book(W, 1); print(f"{k:28s} gross {s(a):+.2f} net {s(n):+.2f} at double cost {s(book(W, 0, 2)[1]):+.2f} | one later gross {s(b):+.2f} net {s(nb):+.2f} | gross by year", a.groupby(a.index.year).apply(s).round(1).to_dict())
X = pd.concat({f"{c}{l}": Z[c].shift(l) for c in Z for l in range(3)}, axis=1); Y = Z.shift(-1); out = []
for t in range(250, len(Z), 21):
    a = X.iloc[:t - 1].dropna().index; A = X.loc[a].to_numpy(); b = np.linalg.solve(A.T @ A + 200 * np.eye(A.shape[1]), A.T @ Y.loc[a].fillna(0).to_numpy()); k = X.index[t:t + 21]; out.append(pd.DataFrame(X.loc[k].to_numpy() @ b, k, Z.columns))
F = pd.concat(out); H = Z.cov() + .05 * np.eye(3); W = pd.DataFrame(F.to_numpy() @ np.linalg.inv(H), F.index, F.columns); W = W / W.abs().sum(axis=1).mean(); a, n = book(W.reindex(Z.index)); b, nb = book(W.reindex(Z.index), 1); print(f"linear system, three bonds: gross {s(a):+.2f} net {s(n):+.2f} | one later {s(b):+.2f} net {s(nb):+.2f} | net by year", n.groupby(n.index.year).apply(s).round(1).to_dict())
