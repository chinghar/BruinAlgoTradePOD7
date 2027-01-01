"""Daily measures up to a cut with each stock's ten-minute path taken relative to its industry (2-digit SIC, at least 5 members, else the market). Usage: feat2.py [cut_bin]"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
RAW = Path("data/v2/raw"); HERE = Path(__file__).parent
NM = pd.read_parquet(HERE / "names.parquet"); SIC = None
def ind(y):
    global SIC
    if SIC is None or SIC[0] != y: d = pd.read_parquet(RAW / f"crsp_{y}.parquet", columns=["permno", "siccd"]).drop_duplicates("permno", keep="last"); SIC = (y, d.set_index("permno").siccd // 100)
    return SIC[1]
def feats(f, cut):
    day = pd.Timestamp(f.stem); nm = NM[(NM.namedt <= day) & (NM.nameendt >= day)].drop_duplicates("ticker", keep=False).set_index("ticker").permno; d = pd.read_parquet(f); d["permno"] = d.sym.map(nm); d = d.dropna(subset=["permno"]); s, ids = pd.factorize(d.permno.astype(int)); S = len(ids); A = {c: np.zeros((S, 39)) for c in ("n", "p", "v", "pv")}
    for c in A: A[c][s, d.b.to_numpy()] = d[c].to_numpy(float)
    n, p, v, pv = (A[c][:, :cut] for c in ("n", "p", "v", "pv")); m = n > 0; dol = (v * pv).sum(1); keep = (dol > 5e6) & (m.sum(1) >= cut - 6); n, p, v, pv, m, ids, dol = n[keep], p[keep], v[keep], pv[keep], m[keep], np.asarray(ids)[keep], dol[keep]; S = len(ids)
    lp = pd.DataFrame(np.log(np.where(m, p, np.nan))).ffill(axis=1).bfill(axis=1).to_numpy(); rr = np.diff(lp, axis=1); g = ind(day.year).reindex(ids).fillna(99).to_numpy(int); mk = np.clip(rr, -.02, .02).mean(0); base = np.tile(mk, (S, 1))
    for q in np.unique(g):
        c = g == q
        if c.sum() >= 5: t = np.clip(rr[c], -.02, .02).sum(0); base[c] = (t - np.clip(rr[c], -.02, .02)) / (c.sum() - 1)      # industry without the stock itself
    x = np.hstack([np.zeros((S, 1)), np.cumsum(rr - base, 1)]); N, V = n.sum(1, keepdims=True), v.sum(1, keepdims=True); wn, wv = n / N, v / V; x = x - (wv * x).sum(1, keepdims=True); o = dict(permno=ids, n=N[:, 0], v=V[:, 0], dol=dol)
    o["Di"] = (wn * x).sum(1); o["last_i"] = x[:, -1]; o["first_i"] = x[:, 0]; o["Dti"] = ((wn - 1 / cut) * x).sum(1); o["k2i"] = (wv * x ** 2).sum(1); tot = (pv - p) / np.maximum(p, 1e-9) * m; o["Dwi"] = -(wv * tot).sum(1)
    a = np.minimum(v, 5 * np.median(v, 1, keepdims=True)); o["Dcap"] = ((wn - a / a.sum(1, keepdims=True)) * x).sum(1); a = np.sqrt(v); o["Droot"] = ((wn - a / a.sum(1, keepdims=True)) * x).sum(1)
    h = cut // 2; o["Dam"], o["Dpm"] = ((wn - wv) * x)[:, :h].sum(1), ((wn - wv) * x)[:, h:].sum(1); sz = np.log(np.maximum(v, 1) / np.maximum(n, 1)) * m; k = m.sum(1, keepdims=True); sz = np.where(m, sz - sz.sum(1, keepdims=True) / k, 0); sz = sz - sz.mean(0); xx = x - x.mean(1, keepdims=True); o["covs"] = -(sz * xx).mean(1); o["cors"] = o["covs"] / np.sqrt((sz ** 2).mean(1) * (xx ** 2).mean(1))
    dx = np.diff(x, axis=1)
    for c, y in dict(n=n, v=v).items(): q = np.log(np.maximum(y, 1)); q = q - q.mean(1, keepdims=True); q = q - q.mean(0); o["sz_"[:0] + "hl_" + c] = .5 * (x[:, :-1] * q[:, 1:] - x[:, 1:] * q[:, :-1]).sum(1); o["vr_" + c] = (dx * .5 * (q[:, 1:] + q[:, :-1])).sum(1); o["vl_" + c] = (dx[:, 1:] * q[:, 1:-1]).sum(1); o["pl_" + c] = (dx[:, :-1] * q[:, 2:]).sum(1)
    o["hl_s"] = .5 * (x[:, :-1] * sz[:, 1:] - x[:, 1:] * sz[:, :-1]).sum(1); o["sl_s"], o["pl_s"] = (dx[:, 1:] * sz[:, 1:-1]).sum(1), (dx[:, :-1] * sz[:, 2:]).sum(1)
    o = pd.DataFrame(o); o.insert(0, "date", day); return o.astype({c: "float32" for c in o.columns if c not in ("date", "permno")})
def job(a): return feats(*a)
if __name__ == "__main__":
    cut = int(sys.argv[1]) if len(sys.argv) > 1 else 37; F = sorted((RAW / "bins").glob("*.parquet")); F = [f for f in F if f.stat().st_size > 1000]
    with ProcessPoolExecutor(3) as ex: o = pd.concat(ex.map(job, [(f, cut) for f in F], chunksize=8), ignore_index=True)
    o.to_parquet(HERE / f"ind{cut}.parquet"); print(len(F), "days", len(o), "rows"); print((o.drop(columns=["date","permno"]).std() * 1e4).round(2).to_dict())
