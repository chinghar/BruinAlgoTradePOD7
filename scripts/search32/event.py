"""Cloud states on heavy-volume days against ordinary days: forward returns from the next open. 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
from netspec.edge import engine as g
O = Path(__file__).parent / "mp"; P = g.load(2004, 2012); D, ids = P["days"], P["ids"]; ok = P["ok"].to_numpy(); X = np.load(O / "X.npy", mmap_mode="r"); nm = pd.read_csv(O / "names.csv", header=None)[0].tolist(); T, N = ok.shape; yr = D.year.to_numpy()
vol = np.full((T, N), np.nan)
for y in range(2004, 2013):
    d = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", "total_dollar_m"]); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); vol[i[k], j[k]] = d.total_dollar_m.astype(float).to_numpy()[k]
rel = vol / pd.DataFrame(vol).rolling(20, min_periods=10).median().shift().to_numpy(); n, dd = np.log1p(P["night"].clip(-.5, .5).to_numpy()), np.log1p(P["day"].clip(-.5, .5).to_numpy()); tot = pd.DataFrame(np.nan_to_num(n + dd)); sd = ((1 + P["night"]) * (1 + P["day"]) - 1).clip(-.25, .25).rolling(60, min_periods=40).std().shift().clip(lower=.005).to_numpy()
cum = tot.cumsum().to_numpy(); f = lambda h: np.vstack([cum[h:], np.full((h, N), np.nan)]) - cum - np.vstack([np.nan_to_num(n)[1:], np.full((1, N), np.nan)])      # from next open to close of day t+h
Y = {h: f(h) for h in (1, 5, 20)}; Y["night"] = np.vstack([n[1:], np.full((1, N), np.nan)])
Y = {h: np.clip((v - np.nanmean(np.where(ok, v, np.nan), 1, keepdims=True)) / sd, -8, 8) for h, v in Y.items()}
ev = ok & (rel > 2.5); od = ok & (rel > .5) & (rel < 1.5); print("heavy days per year", {y: int(ev[yr == y].sum()) for y in range(2005, 2013)})
def tstat(x, y, u):
    a = np.where(u, x * y, np.nan); w = u.sum(1); m = np.nansum(a, 1); b = np.nansum(np.where(u & np.isfinite(y), x ** 2, np.nan), 1); use = (w >= 3) & (b > 0) & (yr >= 2005); B = m[use].sum() / b[use].sum(); e = m[use] - B * b[use]; L = 20; v = (e ** 2).sum() + 2 * sum((1 - k / (L + 1)) * (e[k:] * e[:-k]).sum() for k in range(1, L + 1)); return B * 100, B * b[use].sum() / np.sqrt(v)
rows = []
for q, k in enumerate(nm):
    x = np.asarray(X[:, :, q], float); r = {"state": k}
    for h in ("night", 1, 5, 20):
        b, t = tstat(x, Y[h], ev & np.isfinite(x)); r[f"{h} heavy"] = f"{b:5.1f} ({t:4.1f})"
        if h in (1, 5): b, t = tstat(x, Y[h], od & np.isfinite(x)); r[f"{h} plain"] = f"{b:5.1f} ({t:4.1f})"
    rows.append(r)
print("slope: percent of one daily sd per unit of state (t)"); print(pd.DataFrame(rows).to_string())
