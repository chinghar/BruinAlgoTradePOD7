"""Daily measures of each stock's trade cloud up to a cut (default 15:40), from ten-minute bins. Usage: feat.py [cut_bin]"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
RAW = Path("data/v2/raw/bins")
def corr(a, b, m):
    k = m.sum(1); a = np.where(m, a, 0); b = np.where(m, b, 0); ma, mb = a.sum(1) / k, b.sum(1) / k; a, b = np.where(m, a - ma[:, None], 0), np.where(m, b - mb[:, None], 0); return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
def rank(a, m): return pd.DataFrame(np.where(m, a, np.nan)).rank(axis=1).to_numpy()
def feats(f, cut):
    d = pd.read_parquet(f); s, syms = pd.factorize(d.sym); S = len(syms); A = {c: np.zeros((S, 39)) for c in ("n", "p", "v", "pv")}
    for c in A: A[c][s, d.b.to_numpy()] = d[c].to_numpy(float)
    n, p, v, pv = (A[c][:, :cut] for c in ("n", "p", "v", "pv")); m = n > 0; N, V = n.sum(1), v.sum(1); pbar, vw, mid = (n * p).sum(1) / N, (v * pv).sum(1) / V, (v * p).sum(1) / V; tw = np.where(m, p, np.nan); twap = np.nanmean(tw, 1)
    lp = pd.DataFrame(np.log(tw)).ffill(axis=1).bfill(axis=1).to_numpy(); x = lp - np.median(lp - lp[:, :1], 0)[None]; x = x - x.mean(1, keepdims=True); o = dict(sym=syms, n=N, v=V, dol=(v * pv).sum(1), pbar=pbar, vwap=vw, twap=twap, last=np.exp(lp[:, -1]), first=np.exp(lp[:, 0]), nb=m.sum(1))
    o["D"], o["Dw"], o["Db"], o["Dt"] = np.log(pbar / vw), np.log(mid / vw), np.log(pbar / mid), np.log(pbar / twap); w = v / V[:, None]; o["k2"] = (w * (np.log(np.where(m, p, 1)) - np.log(mid)[:, None]) ** 2 * m).sum(1)
    g = np.minimum(np.arange(cut) // 13, 2); bp = np.zeros_like(p)
    for q in range(3): c = g == q; nn = n[:, c].sum(1); bp[:, c] = ((n[:, c] * p[:, c]).sum(1) / np.maximum(nn, 1))[:, None]
    bm = (v * bp).sum(1) / V; o["Ds"], o["Df"] = np.log(pbar / bm), np.log(bm / mid)      # slow (two-hour blocks) and fast parts of the between-bin arm
    a = v * pv / np.maximum(n, 1); o["mte"], o["mter"] = corr(a, p, m), corr(rank(a, m), rank(p, m), m); o["cpv"], o["cpn"] = corr(v, p, m), corr(n, p, m)
    for k, y in dict(n=n, v=v, a=a / np.where(m, p, 1)).items():
        q = np.log(np.maximum(y, 1)); q = q - q.mean(1, keepdims=True); q = q - q.mean(0, keepdims=True); rr = np.diff(x, axis=1); o["lev_" + k] = .5 * (x[:, :-1] * q[:, 1:] - x[:, 1:] * q[:, :-1]).sum(1); o["lead_" + k], o["lag_" + k], o["same_" + k] = (rr[:, 1:] * q[:, 1:-1]).sum(1), (rr[:, :-1] * q[:, 2:]).sum(1), (rr * .5 * (q[:, 1:] + q[:, :-1])).sum(1)
    o = pd.DataFrame(o); o.insert(0, "date", pd.Timestamp(f.stem)); return o.astype({c: "float32" for c in o.columns if c not in ("date", "sym")})
def job(a): return feats(*a)
if __name__ == "__main__":
    cut = int(sys.argv[1]) if len(sys.argv) > 1 else 37; F = sorted(RAW.glob("*.parquet")); F = [f for f in F if f.stat().st_size > 1000]
    with ProcessPoolExecutor(3) as ex: o = pd.concat(ex.map(job, [(f, cut) for f in F], chunksize=8), ignore_index=True)
    o.to_parquet(Path(__file__).parent / f"feat{cut}.parquet"); print(len(F), "days", len(o), "rows"); print(o.describe().T[["mean", "std", "min", "max"]].round(5).to_string())
