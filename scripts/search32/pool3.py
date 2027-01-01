"""Two additions tried on design years: (1) each stock's thermometer error: mean gap between what came and what was priced over the windows that expired in the past year; (2) bets sized by risk."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); from pool2 import *
def offset(Z, years=1.):
    """Past mean of (log volatility that came - priced), against the day's average, over windows of the same stock that expired within the past year; shrunk by n / (n + 3)."""
    g = q.centred(Z.rv - Z.iv, Z["T"]).clip(-1, 1); o = np.zeros(len(Z), "float32")
    a = pd.DataFrame({"g": Z.g, "p": Z.permno, "f": Z.fri, "x": g}).groupby(["g", "p", "f"]).x.mean().reset_index(); key = lambda g_, p_: g_.to_numpy().astype("int64") * 10 ** 9 + p_.to_numpy().astype("int64"); a["k"] = key(a.g, a.p); a = a.sort_values(["k", "f"]); day = lambda s: s.to_numpy().astype("datetime64[D]").astype("int64"); W = 10 ** 5; ak = a.k.to_numpy() * W + day(a.f); cs = np.concatenate([[0], np.cumsum(a.x.to_numpy())]); zk, zd = key(Z.g, Z.permno) * W, day(Z.date); hi, lo = np.searchsorted(ak, zk + zd, side="left"), np.searchsorted(ak, zk + zd - int(365 * years), side="left"); n = hi - lo; return pd.Series(np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1) * n / (n + 3), 0), Z.index)
def teach3(Z, years, own=.5, extra=None, span=8):
    yr = Z.fri.dt.year.to_numpy(); yc = q.centred(Z.y.clip(-1, 2), Z["T"]).to_numpy(); out, tx, G, W = pd.Series(np.nan, Z.index), pd.Series(np.nan, Z.index), Z.g.to_numpy(), {}; u = Z.traded / Z.lev
    for a in years:
        past = (yr < a) & (yr >= a - span) & (G == 0); b, _ = q.budget(Z, past); F = q.forces(Z.assign(t=Z["T"]), b)
        if extra is not None: F["offset"] = q.centred(extra, Z["T"])
        F = F.to_numpy(); w0 = np.linalg.solve(F[past].T @ F[past], F[past].T @ yc[past]); W[a] = w0.round(3)
        for g in np.unique(G):
            now = (yr == a) & (G == g); w, pg = w0, (yr < a) & (yr >= a - span) & (G == g); gm = u[past].groupby(Z.n[past]).mean()
            if g and own and len(np.unique(yr[pg])) >= 2: w1 = np.linalg.lstsq(F[pg], yc[pg], rcond=None)[0]; w = (1 - own) * w0 + own * w1; gm = u[pg].groupby(Z.n[pg]).mean()
            out[now] = F[now] @ w; tx[now] = Z.n[now].map(gm).fillna(gm.mean())
    return out, tx * Z.lev, W
if __name__ == "__main__":
    Z = load2(("far_design", "eu_far_2004_2012", "others_far_design")); e1 = offset(Z); yr = range(2006, 2013)
    for lab, ex in (("law", None), ("law + thermometer error", e1), ("law + error over 3 years", offset(Z, 3.))):
        f, tx, W = teach3(Z, yr, extra=ex); ok = f.notna(); r = pd.DataFrame({"f": f[ok], "y": Z.y[ok]}).groupby(Z["T"][ok]).rank(); ic = r.f.groupby(Z["T"][ok]).corr(r.y); print(lab, "rank skill", ic.groupby(ic.index // 10 ** 9).mean().round(3).to_dict(), W[2012])
        for sc in (1., 1.33):
            for nm, k in {"fresh": Z.g > 0, "US common": Z.g == 0}.items(): k = k & ok; show(f"  {nm} caution {.6 * sc:.1f}", Z[k], f[k], tx[k], sc)
