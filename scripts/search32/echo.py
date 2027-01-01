"""Echo scan: does heavy buying at day t push the price again exactly tau days later? One market, all delays."""
import numpy as np, pandas as pd, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
O = Path(__file__).parent / "asia"; k, N, smax = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); L = lambda n: pd.read_parquet(O / f"{k}_{n}.parquet").astype("float32")
lp, to, dv = L("lp"), L("to"), L("dv"); idx = lp.index; r = lp.diff().clip(-.35, .35)
ok = ((dv.rolling(60, min_periods=40).median().shift(1).rank(axis=1, ascending=False) <= N) & r.notna()).values
sd = r.rolling(60, min_periods=40).std().shift(1).clip(lower=.008); y = (r.sub(r.where(ok).mean(axis=1), axis=0) / sd).clip(-4, 4).where(ok)
lt = np.log(to.where(to > 0)); ab = np.exp((lt - lt.rolling(120, min_periods=60).median().shift(1)).clip(-3, 3)); V = np.nan_to_num(ab.values).astype("float32")      # volume as a multiple of normal
def cs(x):
    x = np.where(ok, x, np.nan).astype("float32"); m = np.nanmean(x, 1, keepdims=True); return np.nan_to_num(x - m)
Y = cs(y.values); p = lp.ffill().values.astype("float32"); S = np.nan_to_num(sd.values, nan=.03).astype("float32"); T = len(idx)
def ic(a, b): return np.concatenate([np.einsum("ij,ij->i", a[i:i + 400], b[i:i + 400]) / np.sqrt(np.einsum("ij,ij->i", a[i:i + 400], a[i:i + 400]) * np.einsum("ij,ij->i", b[i:i + 400], b[i:i + 400]) + 1e-9) for i in range(0, len(a), 400)])
def one(tau):
    o = {n: [] for n in ("volume", "volume x loss since", "volume x gain since")}
    for a in range(tau, T, 400):
        b = min(a + 400, T); g = (p[a - 1:b - 1] - p[a - tau:b - tau]) / (S[a:b] * tau ** .5); v = np.minimum(V[a - tau:b - tau], 8); o_ = ok[a:b]
        for n, x in (("volume", v), ("volume x loss since", v * np.clip(-g, 0, 3)), ("volume x gain since", v * np.clip(g, 0, 3))):
            x = np.where(o_, np.nan_to_num(x), np.nan); x = x / (np.nanstd(x, 1, keepdims=True) + 1e-9); x = np.nan_to_num(np.clip(x - np.nanmean(x, 1, keepdims=True), -4, 4)); o[n].append(ic(Y[a:b], x))
    return [(n, tau, (c := np.concatenate(v)[200:]).mean() * 1e4, c.mean() / c.std() * len(c) ** .5) for n, v in o.items()]
with ThreadPoolExecutor(4) as ex: q = pd.DataFrame([z for r_ in ex.map(one, range(2, smax + 1)) for z in r_], columns=["x", "lag", "ic", "t"])
q.to_csv(O / f"echo_{k}.csv", index=False)
for n, g in q.groupby("x", sort=False):
    g = g.set_index("lag").sort_index(); b5 = g.ic.rolling(5, center=True).mean(); print("==", k, n, "| 5-delay averages of IC (bp) at", {i: round(b5[i], 1) for i in range(20, smax - 2, 10)}); base = g.ic.rolling(61, center=True, min_periods=30).median(); dev = (g.ic - base).rolling(5, center=True).mean(); s = dev.std(); print("   strongest lines:", {i: f"{dev[i]:.0f} ({dev[i] / s:.1f} sd)" for i in dev.abs().sort_values(ascending=False).index[:12]})
