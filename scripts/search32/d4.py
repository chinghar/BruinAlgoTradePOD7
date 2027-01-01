"""What is in the full-day file's arm that the clean ordinary-trade arm lacks? Opening print, closing print, off-market prints. Days with bins only."""
from dpan import *
import b2, bpan
F, _ = bpan.load(37); H, days = bpan.load(39); V = arms(); I = daily(["avg_price_m", "total_vol_m", "oprc", "osize", "cprc", "csize", "vw_price_m"]); d, _ = prints(); d = d[d.t.isin([1, 2])]; P_ = I["avg_price_m"]; Vt = I["total_vol_m"]
C_ = {"clean arm to 16:00": H["D"], "off-market prints": grid(d, d.v.to_numpy() / Vt[d.i, d.j] * np.log(P_[d.i, d.j] / d.p.to_numpy())), "opening print": I["osize"] / Vt * np.log(P_ / I["oprc"]), "closing print": I["csize"] / Vt * np.log(P_ / I["cprc"])}; U = ok & np.isfinite(H["D"]) & np.isfinite(V["D0"]); U[~np.isin(np.arange(T), days)] = False
for k in ("D0", "D1"):
    y = V[k][U]; X = np.stack([np.nan_to_num(c[U]) for c in C_.values()], 1); lim = np.abs(y) < .01; b = np.linalg.lstsq(np.c_[np.ones(lim.sum()), X[lim]], y[lim], rcond=None)[0]; r_ = y[lim] - np.c_[np.ones(lim.sum()), X[lim]] @ b; print(k, "weights", dict(zip(C_, b[1:].round(2))), "R2", round(float(1 - r_.var() / y[lim].var()), 3))
print("days", len(days)); M = {k: z(np.clip(np.nan_to_num(c) / sd, -1.5, 1.5), U=U) for k, c in C_.items()}; M["file arm all prints"] = z(np.clip(V["D0"] / sd, -1.5, 1.5), U=U); M["file arm less opening"] = z(np.clip(V["D1"] / sd, -1.5, 1.5), U=U)
for k, q in M.items(): print(f"{k:24s}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(q, a, b, U)) for a, b in ((1, 1), (2, 5), (6, 10), (1, 10))))
