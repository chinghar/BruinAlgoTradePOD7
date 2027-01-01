"""Same scan, lined up on the calendar: buying exactly m months ago, due in j trading days (j > 0) or due |j| days ago (j < 0)."""
import numpy as np, pandas as pd, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
O = Path(__file__).parent / "asia"; k, N = sys.argv[1], int(sys.argv[2]); y0, y1 = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("1900", "2100"); L = lambda n: pd.read_parquet(O / f"{k}_{n}.parquet").astype("float32")
lp, to, dv = L("lp"), L("to"), L("dv"); idx = lp.index; r = lp.diff().clip(-.35, .35)
ok = ((dv.rolling(60, min_periods=40).median().shift(1).rank(axis=1, ascending=False) <= N) & r.notna()).values
sd = r.rolling(60, min_periods=40).std().shift(1).clip(lower=.008); y = (r.sub(r.where(ok).mean(axis=1), axis=0) / sd).clip(-4, 4).where(ok)
lt = np.log(to.where(to > 0)); base = lt.rolling(120, min_periods=60).median().shift(1); ab = np.exp((lt - base).clip(-3, 3)); V = np.nan_to_num(ab.values).astype("float32")
def cs(x):
    x = np.where(ok, x, np.nan).astype("float32"); return np.nan_to_num(x - np.nanmean(x, 1, keepdims=True))
Y = cs(y.values); YV = cs(np.clip((lt - base).values, -2, 3)); p = lp.ffill().values.astype("float32"); S = np.nan_to_num(sd.values, nan=.03).astype("float32"); T = len(idx); use = (idx >= y0) & (idx <= y1 + "-12-31")
def ic(a, b): return np.einsum("ij,ij->i", a, b) / np.sqrt(np.einsum("ij,ij->i", a, a) * np.einsum("ij,ij->i", b, b) + 1e-9)
def one(a_):
    m, j = a_; an = idx.searchsorted(idx - pd.DateOffset(months=m), side="right") - 1 + j; t = np.flatnonzero((an >= 150) & use & (an < np.arange(T) - 2)); o = {n: [] for n in ("volume", "volume x loss since", "volume -> volume")}
    for c in np.array_split(t, max(len(t) // 400, 1)):
        q = an[c]; g = (p[c - 1] - p[q]) / (S[c] * np.sqrt(c - q)[:, None]); v = np.minimum(V[q], 8); w = ok[c]
        for n, x, yy in (("volume", v, Y), ("volume x loss since", v * np.clip(-g, 0, 3), Y), ("volume -> volume", v, YV)):
            x = np.where(w, np.nan_to_num(x), np.nan); x = x / (np.nanstd(x, 1, keepdims=True) + 1e-9); x = np.nan_to_num(np.clip(x - np.nanmean(x, 1, keepdims=True), -4, 4)); o[n].append(ic(yy[c], x))
    return [(n, m, j, (z := np.concatenate(v)).mean() * 1e4, z.mean() / z.std() * len(z) ** .5) for n, v in o.items()]
M = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [3, 4, 5, 6, 7, 8, 9, 12]
with ThreadPoolExecutor(4) as ex: q = pd.DataFrame([z for r_ in ex.map(one, [(m, j) for m in M for j in range(-20, 21)]) for z in r_], columns=["x", "m", "j", "ic", "t"])
q.to_csv(O / f"echo2_{k}.csv", index=False)
for n, g in q.groupby("x", sort=False):
    s = g.pivot(index="m", columns="j", values="ic"); s = s.T.rolling(3, center=True).mean().T; print("==", k, n, "| IC in bp; column = days until the anniversary"); print(s.iloc[:, 1:-1:2].round(0).astype(int).to_string())
