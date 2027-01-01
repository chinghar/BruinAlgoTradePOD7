"""E12 (A3/G2): long-only minimum-variance books on 49 KF industries from a 252-day daily covariance, cleaned by
Marchenko-Pastur eigenvalue clipping or Ledoit-Wolf, and an inverse-variance/HRP-lite control. Monthly.
Alpha vs FF5+Mom (late) / FF3+Mom (early). Cost 10 bps on weight changes."""
import numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.covariance import LedoitWolf
from netspec.edge import data, bt, stocks

ind = data.kf("49_Industry_Portfolios_daily")
F = stocks.factors_monthly()


def mp_clean(X):
    T, N = X.shape
    sd = X.std(0)
    C = np.corrcoef(X.T)
    ev, V = np.linalg.eigh(C)
    lmax = (1 + np.sqrt(N / T)) ** 2
    noise = ev < lmax
    ev2 = ev.copy()
    ev2[noise] = ev[noise].mean()
    C2 = V @ np.diag(ev2) @ V.T
    d = np.sqrt(np.diag(C2))
    C2 = C2 / np.outer(d, d)
    return C2 * np.outer(sd, sd)


def minvar_longonly(S):
    # min w'Sw s.t. sum w = 1, w >= 0 via projected iteration (small N)
    n = len(S)
    w = np.ones(n) / n
    L = np.linalg.eigvalsh(S).max()
    for _ in range(500):
        w = w - (S @ w) / L
        # project onto simplex
        u = np.sort(w)[::-1]; css = np.cumsum(u); k = np.nonzero(u * np.arange(1, n + 1) > (css - 1))[0][-1]
        w = np.maximum(w - (css[k] - 1) / (k + 1), 0)
    return w


res = []
for seg_name, seg in zip(["early", "late"], data.segments(ind)):
    seg = seg.dropna(axis=1, how="any")
    me = seg.index.to_series().groupby(seg.index.to_period("M")).max().values
    mret = (1 + seg).groupby(seg.index.to_period("M")).prod() - 1
    mret.index = me
    books = {k: {} for k in ["mv_mp", "mv_lw", "mv_sample", "invvar", "ew"]}
    for t in me:
        X = seg.loc[:t].iloc[-252:]
        if len(X) < 252: continue
        Xv = X.values
        books["mv_mp"][t] = minvar_longonly(mp_clean(Xv))
        books["mv_lw"][t] = minvar_longonly(LedoitWolf().fit(Xv).covariance_)
        books["mv_sample"][t] = minvar_longonly(np.cov(Xv.T))
        iv = 1 / Xv.var(0); books["invvar"][t] = iv / iv.sum()
        books["ew"][t] = np.ones(Xv.shape[1]) / Xv.shape[1]
    for k, b in books.items():
        w = pd.DataFrame(b, index=seg.columns).T
        o = bt.run(w, mret, 10)
        ex = o["net"] - F["RF"].reindex(o.index)
        facs = ["Mkt-RF", "SMB", "HML", "Mom"] + (["RMW", "CMA"] if seg_name == "late" else [])
        a, t_, be = bt.alpha(ex, F.reindex(o.index)[facs], 6)
        rec = o["net"][o.index > o.index.max() - pd.DateOffset(years=5)]
        res.append(dict(seg=seg_name, book=k, n=len(o), sr=bt.sharpe(ex, 12), vol=ex.std() * np.sqrt(12),
                        to=o["turnover"].mean(), alpha_ann=a * 12, alpha_t=t_, b_mkt=be["Mkt-RF"], ret5=float(rec.sum())))
df = pd.DataFrame(res)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
bt.log({"id": "E12", "family": "A3/G2 cleaned min-variance", "desc": "long-only min-var on 49 industries, 252d cov: MP-clipped, Ledoit-Wolf, sample; inverse-variance; EW; monthly; 10bps; alpha FF3+Mom (early) / FF5+Mom (late) NW6",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
