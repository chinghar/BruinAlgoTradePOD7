"""Eight physics laws on closes, tried one by one. Panel A: 8 national indices, scored 1995-2012. Panel B: 47 sector and country futures, 2007-2012. Net of 2 bp a side; entry at the close | one close later."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd
from lx5 import C, N
with contextlib.redirect_stdout(io.StringIO()):
    src = open("scratch/se1.py").read().split("m = R.mean(axis=1)")[0]; exec(src)
B = R.copy(); s = lambda a: a.mean() / a.std() * 252 ** .5
def climb(p):
    """Preisach memory: height climbed since the lowest point after the last time the price stood higher (amount of sleeping demand an up-move wakes)."""
    out, st = np.zeros(len(p)), []
    for t, x in enumerate(p):
        m = x
        while st and st[-1][0] <= x: m = min(m, st.pop()[1])
        out[t] = x - m; st.append((x, m))
    return out
def laws(C, rel):
    X = C.sub(C.mean(axis=1), axis=0) if rel else C; sd = X.rolling(60, min_periods=30).std(); Z = (X / sd).clip(-5, 5); P = X.fillna(0).cumsum(); L = {}
    U = P.apply(lambda c: climb(c.to_numpy())); D = (-P).apply(lambda c: climb(c.to_numpy())); year = sd * 16; L["memory: climb minus fall"] = (U.clip(upper=3 * year) - D.clip(upper=3 * year)) / year; J = (U - U.shift(1) - X.clip(lower=0)).clip(lower=0) - (D - D.shift(1) + X.clip(upper=0)).clip(lower=0); L["memory: loop just closed"] = (J / year).rolling(5).sum()
    a = (Z ** 2 * Z.shift(1) - Z * Z.shift(1) ** 2).rolling(120, min_periods=60).mean(); r5 = Z.rolling(5).sum() / 5 ** .5; e = a.abs(); L["arrow of time: driven goes on, still fades"] = r5 * np.sign(e.sub(e.rolling(500, min_periods=200).median()))
    M = (C.mean(axis=1) / C.mean(axis=1).rolling(60).std()); Zc = (C / C.rolling(60, min_periods=30).std()).clip(-5, 5); xi, xm = Zc.rolling(5).sum(), M.rolling(5).sum(); ar = (Zc.mul(xm.shift(1), axis=0) - xi.shift(1).mul(M, axis=0)).rolling(250, min_periods=120).mean(); L["angular momentum with the market"] = ar.mul(-xm, axis=0) if rel else ar.mul(0).add(xm * 0, axis=0)
    hi, lo = P.rolling(250, min_periods=120).max(), P.rolling(250, min_periods=120).min(); q = (P - lo) / (hi - lo); L["front: laggards follow neighbours"] = (q.mul(-1).add(q.mean(axis=1), axis=0)) if rel else q.mul(0).add(q.mean(axis=1), axis=0) - .5
    g = Z.rolling(5).sum() / 5 ** .5; L["elastic below the yield point, plastic above"] = -g * (g.abs() < 2) + g * (g.abs() >= 2); L["hot springs are weaker"] = -g / (sd / X.rolling(250, min_periods=120).std())
    H = P - P.rolling(60, min_periods=30).mean(); f = pd.DataFrame(np.nan, X.index, X.columns); h = (H / sd).clip(-15, 15)
    for c in X:
        x = h[c].fillna(0).to_numpy(); y = Z[c].fillna(0).to_numpy()
        for t in range(500, len(x), 21): a = slice(t - 500, t - 1); A = np.c_[x[a], y[a], np.r_[0, y[a][:-1]]]; b = np.linalg.solve(A.T @ A + 20 * np.eye(3), A.T @ y[t - 499:t]); k = slice(t, min(t + 21, len(x))); f.iloc[k, f.columns.get_loc(c)] = np.c_[x[k], y[k], y[t - 1:min(t + 20, len(x) - 1)]] @ b
    L["ringing spring, fitted"] = f; L["KNOWN: 250-day trend"] = Z.rolling(250, min_periods=120).sum() / 16; L["KNOWN: 21-day trend"] = Z.rolling(21).sum() / 4.6; return L, X, sd
def score(x, X, sd, lag, cost, a, cuts, rel):
    x = x.sub(x.mean(axis=1), axis=0) if rel else x; w = (x.div(x.abs().mean(axis=1).rolling(250, min_periods=60).mean().shift(1), axis=0).clip(-3, 3) / sd).shift(lag); w = w.sub(w.mean(axis=1), axis=0) if rel else w; w = w * .01 / x.shape[1]; g = (w.shift(1) * X).sum(axis=1)[a:]; t = w.diff().abs().sum(axis=1).shift(1)[a:]; n = g - cost * t; return f"{s(g):+.2f}/{s(n):+.2f} [" + " ".join(f"{s(n[u:v]):+.1f}" for u, v in cuts) + "]"
for nm, T, a, cuts, rels in (("A national indices", C, "1995", (("1995", "2000"), ("2001", "2006"), ("2007", "2012")), (0, 1)), ("B sectors and countries", B, "2007", (("2007", "2008"), ("2009", "2010"), ("2011", "2012")), (1,))):
    for rel in rels:
        L, X, sd = laws(T, rel); print(f"-- {nm}, {'relative' if rel else 'market direction'}: gross/net [net by period] | one close later"); [print(f"   {k:44s} {score(x, X, sd, 0, 2e-4, a, cuts, rel)} | {score(x, X, sd, 1, 2e-4, a, cuts, rel)}") for k, x in L.items() if x.abs().sum().sum() > 0]
