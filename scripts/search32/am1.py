"""Angular momentum with the market mode (one-way coupling): an index that turns behind the market goes on following its recent move. Memory and horizon varied; liquid contracts only; tiered costs; entry at the close | one close later. To 2012."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd
from lx5 import C
with contextlib.redirect_stdout(io.StringIO()):
    src = open("scratch/se1.py").read().split("m = R.mean(axis=1)")[0]; exec(src)
s = lambda a: a.mean() / a.std() * 252 ** .5; vol = V["2009":].median(); nat = [c for c in R if not c.startswith(("STXE6", "ESTX")) or c in ("ESTX50 EUR P",)]; liq = [c for c in R if vol[c] > 400]; print("national", nat, "\nliquid", len(liq), [(c, int(vol[c])) for c in liq])
def signal(C, h, mem, kind="odd"):
    Z = (C / C.rolling(60, min_periods=30).std()).clip(-5, 5); m = Z.mean(axis=1); m = m / m.rolling(250, min_periods=60).std(); xi, xm = Z.rolling(h).sum() / h ** .5, m.rolling(h).sum() / h ** .5; a = Z.mul(xm.shift(1), axis=0).rolling(mem, min_periods=mem // 2).mean(); b = xi.shift(1).mul(m, axis=0).rolling(mem, min_periods=mem // 2).mean(); return ({"odd": a - b, "follows": a, "leads": -b}[kind]).mul(xm, axis=0)
def score(x, C, lag, cost, a, cuts):
    X = C.sub(C.mean(axis=1), axis=0); sd = X.rolling(60, min_periods=30).std(); x = x.sub(x.mean(axis=1), axis=0); w = (x.div(x.abs().mean(axis=1).rolling(250, min_periods=60).mean().shift(1), axis=0).clip(-3, 3) / sd).shift(lag); w = w.sub(w.mean(axis=1), axis=0) * .01 / x.shape[1]; g = (w.shift(1) * X).sum(axis=1)[a:]; n = g - (w.diff().abs() * cost).sum(axis=1).shift(1)[a:]; return f"{s(g):+.2f}/{s(n):+.2f} [" + " ".join(f"{s(g[u:v]):+.1f}" for u, v in cuts) + "]"
ca, cb = (("1995", "1999"), ("2000", "2003"), ("2004", "2007"), ("2008", "2012")), (("2007", "2008"), ("2009", "2010"), ("2011", "2012")); tier = pd.Series({c: 2e-4 if c in nat else 5e-4 for c in R})
for h in (1, 3, 5, 10, 21):
    for mem in (250, 750): x = signal(C, h, mem); y = signal(R[liq], h, mem); z = signal(R[nat], h, mem); print(f"move {h:2d} d, memory {mem}: 8 indices {score(x, C, 0, 2e-4, '1995', ca)} | {score(x, C, 1, 2e-4, '1995', ca)}  liquid futures {score(y, R[liq], 0, tier[liq], '2007', cb)} | {score(y, R[liq], 1, tier[liq], '2007', cb)}  national futures {score(z, R[nat], 0, 2e-4, '2007', cb)}")
for k in ("follows", "leads"): print(k, "only, 5 d, 250:", score(signal(C, 5, 250, k), C, 0, 2e-4, "1995", ca), score(signal(R[liq], 5, 250, k), R[liq], 0, tier[liq], "2007", cb))
