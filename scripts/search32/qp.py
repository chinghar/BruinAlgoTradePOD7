"""Panel of hedged at-the-money straddles entered on every day of each monthly cycle, 1998-2012, held to the front expiry. Everything in a feature is known at the close before the entry day. Output qp_{y0}_{y1}.parquet."""
import sys, time, pathlib; sys.path.insert(0, "src"); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore"); import scipy.sparse as sp
from scipy.stats import norm
from netspec.edge import data, heat
H = pathlib.Path(__file__).parent; IN = pathlib.Path("data/v2/raw/quake"); BPS = 5e-4
ro = lambda x, n, k: pd.DataFrame(x).rolling(n, min_periods=k).mean().to_numpy("float32")
def states(y0, y1):
    """Day x stock arrays of everything a stock shows by itself: heat, quakes, shocks, price change, next earnings date."""
    lk = pd.read_parquet("data/v2/raw/vol/link.parquet"); d = data.crsp_daily(y0, y1, ["permno", "date", "prc", "ret", "shrout", "shrcd"]).drop_duplicates(["permno", "date"]); d = d[d.shrcd.isin([10, 11])]; mk = d.groupby("date").ret.median(); d = d[d.permno.isin(lk.permno)]
    piv = lambda c: d.pivot(index="date", columns="permno", values=c); R = piv("ret"); D, names = R.index, R.columns.to_numpy(); px = piv("prc").abs(); cap = (px * piv("shrout")).to_numpy("float32"); ratio = px / px.shift(1) - 1; rx = ratio.where((np.log1p(R) - np.log1p(ratio)).abs() < .1, R).to_numpy(); r = R.to_numpy(); rc = np.clip(r, -.5, .5); e = rc - mk.reindex(D).to_numpy()[:, None]
    a = pd.read_parquet("data/v2/raw/ibes/actu_1997_2024.parquet", columns=["ticker", "anndats", "anntims"]); a = a[a.anndats <= D[-1]]; il = pd.read_parquet("data/v2/raw/ibes/ibcrsphist.parquet"); m = a.merge(il[il.score <= 2], on="ticker"); m = m[(m.anndats >= m.sdate) & (m.anndats <= m.edate) & m.permno.isin(names) & (m.anndats >= D[0])].drop_duplicates(["permno", "anndats"]); late = pd.to_timedelta(m.anntims.astype(str), errors="coerce") >= pd.Timedelta("16:00:00"); i0 = D.searchsorted(m.anndats); i0 = np.where(late.to_numpy() & (D[np.minimum(i0, len(D) - 1)] == m.anndats.to_numpy()), i0 + 1, i0); m["i"] = i0; m = m[m.i < len(D)]; m["j"] = np.searchsorted(names, m.permno)
    Q = np.zeros(r.shape, bool); Q[m.i, m.j] = True; Q2 = Q | np.vstack([np.zeros((1, Q.shape[1]), bool), Q[:-1]]); A = np.where(Q2, np.nan, np.abs(rc)) * (np.pi / 2) ** .5; X = {f"h{n}": np.log(np.maximum(ro(A, n, k) * 252 ** .5, .01)).astype("float32") for n, k in ((5, 3), (21, 10), (63, 30), (252, 150))}; X |= {f"s{n}": np.log(np.maximum(np.sqrt(ro(rc ** 2, n, k) * 252), .01)).astype("float32") for n, k in ((21, 15), (63, 40), (252, 180))}
    sd = np.exp(X["h252"]) / 252 ** .5; z = np.nan_to_num(np.abs(e) / np.vstack([np.full((1, e.shape[1]), np.nan), sd[:-1]])); over = np.clip(z - 3, 0, 9); qo = np.where(Q2, over, 0); so = np.where(Q2, 0, over)
    for lab, o_ in (("af", over), ("aq", qo), ("as", so)):                 # aftershock memory of all shocks, of earnings shocks, of unscheduled shocks
        for tau in (3, 10, 40):
            if lab != "af" and tau != 10: continue
            c, out, k = np.zeros(o_.shape[1]), np.zeros(o_.shape, "float32"), np.exp(-1 / tau)
            for t in range(len(o_)): c = k * c + o_[t]; out[t] = c
            X[f"{lab}{tau}"] = np.log1p(out)
    last, c = np.full(r.shape, 250., "float32"), np.full(r.shape[1], 250.)
    for t in range(len(D)): c = np.where(z[t] >= 4, 0, np.minimum(c + 1, 250)); last[t] = c
    X["last"] = last; cs = np.nancumsum(rc, 0); X["ad"] = np.clip(cs - np.vstack([np.zeros((21, cs.shape[1])), cs[:-21]]), -.5, .5).astype("float32"); X["ad12"] = np.clip(cs - np.vstack([np.zeros((252, cs.shape[1])), cs[:-252]]), -1, 1).astype("float32"); X["size"] = np.log(np.maximum(cap, 1)); X["mx5"] = pd.DataFrame(z).rolling(5, min_periods=3).max().to_numpy("float32")
    two = np.nan_to_num(e) + np.vstack([np.nan_to_num(e[1:]), np.zeros((1, e.shape[1]))]); qz = np.full(r.shape, np.nan, "float32"); nxt = np.full(r.shape, np.inf, "float32"); dn = D.to_numpy().astype("datetime64[D]").astype(int)
    for k, g in m.sort_values("i").groupby("j"):
        g_ = g.i.to_numpy(); u = np.abs(two[g_, k]) / sd[np.maximum(g_ - 1, 0), k]
        for q in range(len(g_)):
            w = u[max(0, q - 7):q + 1]; w = w[np.isfinite(w)]
            if len(w) >= 3: qz[min(g_[q] + 2, len(D)):(g_[q + 1] + 2 if q + 1 < len(g_) else len(D)), k] = np.sqrt((np.minimum(w, 12) ** 2).mean())
        ad = np.sort(g.anndats.to_numpy().astype("datetime64[D]").astype(int)); lst = np.searchsorted(ad, dn, side="right") - 1; la = np.where(lst >= 0, ad[np.maximum(lst, 0)], -10 ** 6); lo = np.maximum(dn - 364, la + 45 - 364); ix = np.searchsorted(ad, lo, side="right"); good = (ix < len(ad)); cand = np.where(good, ad[np.minimum(ix, len(ad) - 1)], 10 ** 7); nxt[:, k] = np.where(cand <= dn, cand + 364 - dn, np.inf)
    X["quake"], X["next"] = qz, nxt; return D, names, dict(px=px.to_numpy(), rx=np.nan_to_num(rx), r=np.nan_to_num(r), rc=np.nan_to_num(rc)), X
def peers(D, names, X, cols):
    """Mean state of TNIC neighbours (similarity weights, network of the year before)."""
    net = heat.load_network(); out = {c: np.full(X[c].shape, np.nan, "float32") for c in cols}
    for y in sorted(set(D.year)):
        i = np.flatnonzero(D.year == y); live = np.flatnonzero(np.isfinite(X["h63"][i]).any(0)); W = heat.weights(names[live], D[i[0]], *net)
        for c in cols: B = X[c][np.ix_(i, live)]; ok = np.isfinite(B); S_ = sp.csr_matrix(W); num = (S_ @ np.where(ok, B, 0).T).T; den = (S_ @ ok.T.astype("float64")).T; out[c][np.ix_(i, live)] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return out
def straddles(D, names, P, lk, t, last, q):
    """At-the-money straddles of day t: one row per stock."""
    q = q.merge(lk, on="secid"); d = D[t]; q = q[(q.sdate <= d) & (q.edate >= d)]; q["j"] = np.searchsorted(names, q.permno); q = q[(q.j < len(names))]; q = q[names[q.j] == q.permno]; q["S"] = P["px"][t, q.j]; c, p = (q[q.cp == s] for s in "CP"); m = c.merge(p, on=["j", "secid", "k"], suffixes=("", "_p")); m["m"] = np.abs(np.log(m.k / m.S)); m = m[m.m < .05].sort_values(["score", "m"]).drop_duplicates("j"); m["mid"] = (m.bid + m.ask + m.bid_p + m.ask_p) / 2; m["hs"] = (m.ask - m.bid + m.ask_p - m.bid_p) / 2 / m.mid; m["ivm"] = np.where((m.iv > 0) & (m.iv_p > 0), (m.iv + m.iv_p) / 2, np.nan); m["v"] = np.minimum(m.vol, m.vol_p); m["o"] = np.minimum(m.oi, m.oi_p); return m[["j", "k", "S", "mid", "hs", "ivm", "v", "o"]].reset_index(drop=True)
def build(y0, y1, first):
    t0 = time.time(); D, names, P, X = states(y0, y1); print("states", len(D), len(names), round(time.time() - t0), flush=True); PE = peers(D, names, X, ["h21", "h63", "af10", "mx5"]); print("peers", round(time.time() - t0), flush=True); lk = pd.read_parquet("data/v2/raw/vol/link.parquet"); F = sorted(IN.glob("*.parquet")); rows, prev = [], (None, None)
    for f in F:
        d = pd.Timestamp(f.stem)
        if d < pd.Timestamp(first) or d > D[-1]: continue
        t = D.get_loc(d); q = pd.read_parquet(f)
        if not len(q): continue
        fri = pd.Timestamp(q.fri.iloc[0]); last = D.searchsorted(fri, side="right") - 1; m = straddles(D, names, P, lk, t, last, q.drop(columns="fri")); pv, prev = prev, ((fri, t), m.set_index("j").ivm)
        if pv[0] != (fri, t - 1) or last - t < 7 or fri > D[-1]: continue                        # the first day of a cycle only gives the signal
        m["ivs"] = pv[1].reindex(m.j).to_numpy(); j = m.j.to_numpy(); ok = (m.hs <= .125) & (m.S >= 10) & (m.ivm > 0) & (m.ivs > 0) & np.isfinite(X["h63"][t - 1, j]) & np.isfinite(X["h252"][t - 1, j]); m = m[ok].reset_index(drop=True); j = m.j.to_numpy()
        if len(m) < 50: continue
        w = slice(t, last + 1); rx, rt = P["rx"][w][:, j].copy(), P["r"][w][:, j].copy(); rx[0] = rt[0] = 0; S = m.S.to_numpy() * np.cumprod(1 + rx, 0); Dv = np.vstack([np.zeros(len(j)), S[:-1] * (rt - rx)[1:]]); T = np.maximum(np.asarray((D[last] - D[w]).days) / 365, 1e-9)[:, None]; s = m.ivm.to_numpy() * np.sqrt(T); dl = 2 * norm.cdf(np.log(S / m.k.to_numpy()) / s + s / 2) - 1; dl[-1] = 0; pnl = np.abs(S[-1] - m.k.to_numpy()) - (dl[:-1] * (S[1:] - S[:-1] + Dv[1:])).sum(0); tr = (np.abs(np.diff(np.vstack([np.zeros(len(j)), dl]), axis=0)) * S).sum(0)
        band = {}
        for bw in (.1, .2, .3):                                                                # hedge only when delta has moved further than the band
            hd = np.empty(dl.shape); c_ = dl[0]; hd[0] = c_
            for u in range(1, len(dl) - 1): c_ = np.where(np.abs(dl[u] - c_) > bw, dl[u], c_); hd[u] = c_
            hd[-1] = 0; band[f"y{int(bw * 100)}"] = (np.abs(S[-1] - m.k.to_numpy()) - (hd[:-1] * (S[1:] - S[:-1] + Dv[1:])).sum(0)) / m.mid.to_numpy() - 1; band[f"sc{int(bw * 100)}"] = BPS * (np.abs(np.diff(np.vstack([np.zeros(len(j)), hd]), axis=0)) * S).sum(0) / m.mid.to_numpy()
        o = {c: v[t - 1, j] for c, v in X.items()} | {"p_" + c: v[t - 1, j] for c, v in PE.items()}; o["quake"] = np.where(np.isfinite(o["quake"]), o["quake"], np.nanmedian(o["quake"])); nx = o.pop("next") - (D[t] - D[t - 1]).days; left = (D[last] - D[t]).days; o["nx"] = np.minimum(nx, 120); o["exp"] = ((nx > 0) & (nx <= left)).astype("float32")
        o |= band; o |= dict(t=np.full(len(j), t), fri=np.full(len(j), fri), permno=names[j], n=np.full(len(j), last - t), y=pnl / m.mid.to_numpy() - 1, hs=m.hs.to_numpy(), sc=BPS * tr / m.mid.to_numpy(), lev=(m.S / m.mid).to_numpy(), iv=np.log(m.ivs.to_numpy()), ive=np.log(m.ivm.to_numpy()), v=m.v.to_numpy(), o=m.o.to_numpy(), mid=m.mid.to_numpy(), rv=.5 * np.log(np.maximum((P["rc"][t + 1:last + 1][:, j] ** 2).sum(0) / (last - t) * 252, 1e-4)), ma=np.log(np.maximum(np.abs(P["rc"][t + 1:last + 1][:, j]).mean(0) * (np.pi / 2) ** .5 * 252 ** .5, .01))); rows.append(pd.DataFrame(o))
    Z = pd.concat(rows, ignore_index=True); f8 = [c for c in Z if Z[c].dtype == "float64"]; Z[f8] = Z[f8].astype("float32"); Z["date"] = D[Z.t]; Z.to_parquet(H / f"qp_{y0}_{y1}.parquet"); print("panel", Z.shape, "entry days", Z.t.nunique(), "names a day", round(len(Z) / Z.t.nunique()), round(time.time() - t0), flush=True); return Z
if __name__ == "__main__": Z = build(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]); print(Z.groupby(Z.date.dt.year).agg(n=("y", "size"), y=("y", "mean"), sd=("y", "std"), hs=("hs", "median"), sc=("sc", "median")).round(3).T.to_string())
