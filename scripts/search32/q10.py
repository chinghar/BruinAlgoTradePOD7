"""Shorter versions of the law; neighbours' implied heat; year's distance travelled in units of heat; t values of every term on the whole design."""
from q9 import *
from netspec.edge import heat
import scipy.sparse as sp
fp = H / "piv.npy"
if fp.exists(): Z["p_iv"] = np.load(fp)
else:
    net = heat.load_network(); names = np.sort(Z.permno.unique()); out = np.full(len(Z), np.nan, "float32"); yy = Z.date.dt.year.to_numpy(); tt = Z.t.to_numpy(); jj = np.searchsorted(names, Z.permno)
    for y in range(1998, 2013):
        r_ = np.flatnonzero(yy == y); days = np.unique(tt[r_]); W = sp.csr_matrix(heat.weights(names, pd.Timestamp(Z.date.iloc[r_[0]]), *net)); M = np.full((len(days), len(names)), np.nan); i = np.searchsorted(days, tt[r_]); M[i, jj[r_]] = Z.iv.to_numpy()[r_]; ok = np.isfinite(M); num, den = (W @ np.where(ok, M, 0).T).T, (W @ ok.T.astype(float)).T; A = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan); out[r_] = A[i, jj[r_]]
    np.save(fp, out); Z["p_iv"] = out
Z["pg"] = (Z.p_iv - Z.iv).clip(-.8, .8).fillna(0); Z["far"] = np.minimum(Z.ad12.abs() / np.exp(Z.h252), 2.)
def terms(b, use):
    X = {"b": b.clip(-.8, .25), "b-": b.clip(-.8, 0), "b+": b.clip(0, .25), "aftershock": Z.af10.clip(0, 1.5), "quiet": (Z["last"] >= 249) * 1., "quake due": Z.exp, "none due": (Z.nx > 60) * 1., "fall": -Z.ad.clip(-.4, 0), "rise": Z.ad.clip(0, .12), "year": Z.ad12.clip(-1, 1), "far": Z.ad12.abs().clip(0, 1), "far/heat": Z.far, "peers": Z.pg, "squares": (Z.s63 - Z.h63).clip(-.3, 1)}
    X = pd.DataFrame({c: X[c] for c in use}).astype("float64"); return X - X.groupby(Z.t).transform("mean")
def law(use, span=8, hc=HC, first=2003, last=2012, D=None):
    out = np.full(len(Z), np.nan)
    for y in range(first, last + 1): k, v = (ty < y) & (ty >= y - span), ty == y; X = terms(bud(y, span, hc), use).to_numpy(); A = X[k]; out[v] = X[v] @ np.linalg.solve(A.T @ A, A.T @ Z.yd.to_numpy()[k])
    return out
if __name__ == "__main__":
    full = ["b-", "b+", "aftershock", "quiet", "quake due", "none due", "fall", "rise", "year", "far"]; b = bud(2013, 15, HC); X = terms(b, full + ["far/heat", "peers", "squares"])
    def pooled(use, k): A = X[use].to_numpy()[k]; y = Z.yd.to_numpy()[k]; w = np.linalg.solve(A.T @ A, A.T @ y); S_ = pd.DataFrame(A * (y - A @ w)[:, None]).groupby(Z.fri.to_numpy()[k]).sum().to_numpy(); V = np.linalg.inv(A.T @ A); return w, w / np.sqrt(np.diag(V @ (S_.T @ S_) @ V))
    for use in (full, full + ["peers", "squares"], [c for c in full if c != "far"] + ["far/heat", "peers"]): r1, r2 = pooled(use, E), pooled(use, L); print(pd.DataFrame({"98-05": r1[0], "t": r1[1], "06-12": r2[0], "t ": r2[1]}, index=use).round(3).T.to_string())
    for lab, use in {"ten terms": full, "ten + peers": full + ["peers"], "one b": ["b"] + full[2:], "no quiet": [c for c in full if c != "quiet"], "no rise, year": [c for c in full if c not in ("rise", "year", "quiet")], "far in heat": [c for c in full if c != "far"] + ["far/heat"], "six: b shock due none fall far": ["b", "aftershock", "quake due", "none due", "fall", "far"], "six + peers": ["b", "aftershock", "quake due", "none due", "fall", "far", "peers"], "b only": ["b"], "b + aftershock": ["b", "aftershock"], "b + aftershock + dates": ["b", "aftershock", "quake due", "none due"]}.items(): rows2(lab, law(use))
