"""Aftershock term (sum of past quakes beyond 3 sd, fading with time constant tau), adiabatic term (price change of the last month), halo share; pooled linear fit on 1998-2005, books on 2006-2012; rolling refits."""
from o1 import *
from o6 import Z, E, L, ic, book, sh, yrs, fc, budget, pd, np
I = np.array([sig[t] for t in Z.t]); J = np.searchsorted(names, Z.permno); zz = np.nan_to_num(np.abs(rc) / (np.vstack([np.full((1, rc.shape[1]), np.nan), Ma[252][:-1]]) / 252 ** .5)) if "Ma" in globals() else None
A_ = np.where(Q2, np.nan, np.abs(rc)) * (np.pi / 2) ** .5; Ma252 = ro(A_, 252, 150); z = np.nan_to_num(np.abs(e) / np.vstack([np.full((1, e.shape[1]), np.nan), Ma252[:-1]])); over = np.clip(z - 3, 0, 9)
for tau in (5, 10, 20, 40):
    a = np.exp(-1 / tau); c_ = np.zeros(over.shape[1]); out = np.zeros(over.shape, "float32")
    for t in range(len(over)): c_ = a * c_ + over[t]; out[t] = c_
    Z[f"af{tau}"] = np.log1p(out[I, J])
Z["halo"] = (Z.v252 - Z.m252).fillna(0).clip(-.2, 1); Z["ad"] = Z.mom21.clip(-.5, .5); Z["pg"] = Z.peer.clip(-1, 1); Z["sq"] = Z.exp * np.log(Z.quake.clip(.5, 12)); Z["ad12"] = Z.mom252.clip(-1, 1)
Z.to_parquet(H / "strad_feat4.parquet"); N_ = lambda c: (Z[c] - Z.groupby("t")[c].transform("mean")).fillna(0)
def pooled(cols, k): X = np.column_stack([N_(c)[k] for c in cols]); y = Z.yd[k].to_numpy(); b = np.linalg.solve(X.T @ X, X.T @ y); r_ = pd.DataFrame(X * (y - X @ b)[:, None]).groupby(Z.t[k].to_numpy()).sum().to_numpy(); V_ = np.linalg.inv(X.T @ X); return b, b / np.sqrt(np.diag(V_ @ (r_.T @ r_) @ V_))
for tau in (5, 10, 20, 40): print("tau", tau, *[f"{lab}: b {b[0]:.2f} (t {t[0]:.1f}) aftershock {b[1]:.3f} (t {t[1]:.1f})" for lab, k in (("98-05", E), ("06-12", L)) for b, t in [pooled(["b_heat", f"af{tau}"], k)]])
sets = {"budget": ["b_heat"], "+ aftershock": ["b_heat", "af20"], "+ adiabatic": ["b_heat", "af20", "ad"], "+ halo": ["b_heat", "af20", "ad", "halo"], "+ peers' implied heat": ["b_heat", "af20", "ad", "halo", "pg"], "+ exp": ["b_heat", "af20", "ad", "halo", "pg", "exp"], "+ 12-month": ["b_heat", "af20", "ad", "halo", "pg", "exp", "ad12"]}
for lab, c in sets.items():
    b, t = pooled(c, E); b2, t2 = pooled(c, L); f = sum(w * N_(q) for w, q in zip(b, c)); a = ic(f[L], Z[L]); o = [book(Z[L], m * f[L], fr, hb) for m, fr, hb in ((1, .5, 1), (.6, .5, 1), (.6, .5, .4), (.6, 1, 1), (.6, 1, 2))]
    print(f"{lab:24s} IC {a[0]:.3f} (t {a[1]:.1f}) gross {sh(o[1].gross):.2f} net x1 {sh(o[0].net):.2f} x.6 {sh(o[1].net):.2f} hedge 2bp {sh(o[2].net):.2f} full {sh(o[3].net):.2f} doubled {sh(o[4].net):.2f} n {o[1].n.mean():.0f}", yrs(o[1]), " ".join(f"{q} {x:.2f}({y:.1f})/{u:.2f}({w:.1f})" for q, x, y, u, w in zip(c, b, t, b2, t2)), flush=True)
