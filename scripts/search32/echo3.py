"""The step at the deadline: underwater buying due in the next H days against underwater buying that fell due in the last H days. By month m and by period."""
import numpy as np, pandas as pd, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
O = Path(__file__).parent / "asia"; k, N, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); L = lambda n: pd.read_parquet(O / f"{k}_{n}.parquet").astype("float32")
lp, to, dv = L("lp"), L("to"), L("dv"); idx = lp.index; r = lp.diff().clip(-.35, .35); ok = ((dv.rolling(60, min_periods=40).median().shift(1).rank(axis=1, ascending=False) <= N) & r.notna()).values
sd = r.rolling(60, min_periods=40).std().shift(1).clip(lower=.008); res = r.sub(r.where(ok).mean(axis=1), axis=0); y = (res / sd).clip(-4, 4).where(ok)
base = to.rolling(120, min_periods=60).median().shift(1); ex = np.nan_to_num((to - base).clip(lower=0).values).astype("float32"); now = np.maximum(to.rolling(20, min_periods=10).median().shift(1).values, 1e-5)
def cs(x):
    x = np.where(ok, x, np.nan).astype("float32"); return np.nan_to_num(x - np.nanmean(x, 1, keepdims=True))
Y = cs(y.values); R = np.where(ok, res.values, np.nan); p = lp.ffill().values.astype("float32"); S = np.nan_to_num(sd.values, nan=.03).astype("float32"); T = len(idx)
def force(m, side, c):                                                                       # underwater excess shares bought near the anniversary / today's normal volume
    an = idx.searchsorted(idx[c] - pd.DateOffset(months=m), side="right") - 1; f = np.zeros((len(c), p.shape[1]), "float32")
    for h in range(1, H + 1):
        q = an + side * h; g = (p[c - 1] - p[q]) / (S[c] * np.sqrt(c - q)[:, None]); f += np.nan_to_num(ex[q] * np.clip(-g, 0, 2))
    return f / now[c]
def rk(x, w):
    x = np.where(w & (x > 0), np.log1p(x), np.where(w, 0, np.nan)); x = x - np.nanmean(x, 1, keepdims=True); return np.nan_to_num(x / (np.nanstd(x, 1, keepdims=True) + 1e-9))
def one(m):
    t = np.arange(150 + 23 * m, T); out = []
    for c in np.array_split(t, len(t) // 300 + 1):
        a, b = rk(force(m, 1, c), ok[c]), rk(force(m, -1, c), ok[c]); n = ok[c].sum(1); yy = Y[c]; rr = R[c]
        aa, ab, bb, ay, by = (np.einsum("ij,ij->i", u, v) for u, v in ((a, a), (a, b), (b, b), (a, yy), (b, yy))); de = aa * bb - ab ** 2 + 1e-9                # joint regression: due soon and just passed
        da, db = (bb * ay - ab * by) / de, (aa * by - ab * ay) / de; out.append(pd.DataFrame({"due": da, "passed": db, "diff": da - db}, index=idx[c]))
    return m, pd.concat(out)
with ThreadPoolExecutor(4) as ex_: Z = dict(ex_.map(one, [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]))
tt = lambda s: f"{s.mean() * 1e4:5.0f}({s.mean() / s.std() * len(s) ** .5:4.1f})"
print(k, "slope in own-volatility units x 1e4 per sd of force (t); due = falls due in the next", H, "days, passed = fell due in the last", H)
cut = [("all", "1900", "2100"), ("to 2004", "1900", "2004"), ("2005-2012", "2005", "2012")]
print(pd.DataFrame({m: {f"{c} {l}": tt(z[c].loc[a:b]) for c in ("due", "passed", "diff") for l, a, b in cut} for m, z in Z.items()}).to_string())
