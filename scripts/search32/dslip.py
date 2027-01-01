"""The slip law between days: daily moves on days when the share clock and the trade clock run at different speeds (against their own past 20 days). Daily files, 2005-2012, wide universe."""
from w7 import *
from w3 import multi, clip
good2 = good & (nt > 0) & (vv > 0); n_, v_ = np.where(good2, nt, np.nan), np.where(good2, vv, np.nan); ma = lambda x, k: pd.DataFrame(x).rolling(k, min_periods=int(k * .7)).mean().shift().to_numpy(); U = ok & (yr >= 2005)[:, None] & np.isfinite(sd)
en, ev = n_ / ma(n_, 20), v_ / ma(v_, 20); x = ev - en; ls = np.log(ev / en); r = np.log1p(np.clip(R, -.6, 2)); U &= np.isfinite(x) & np.isfinite(ls); r = r - np.nanmean(np.where(U, r, np.nan), 1, keepdims=True)
def show(X, hs=((1, 1), (1, 5), (1, 10), (1, 20)), u=None, lab=""):
    u = U if u is None else u; C = {k: clip(np.where(u, v, 0), u) for k, v in X.items()}
    for a, b in hs: w, s = multi(list(C.values()), a, b, u, b + 5); print(f"{lab}d{a}-{b} " + "  ".join(f"{k} {p:.3f} (t {p / q:.1f}, {p * C[k][u].std() * 100:.2f})" for k, p, q in zip(C, w, s)), flush=True)
if __name__ == "__main__":
    print("std of x", np.nanstd(np.where(U, np.clip(x, -5, 5), np.nan)).round(3), "std of log size", np.nanstd(np.where(U, ls, np.nan)).round(3)); show({"r|ls|": r * np.abs(ls), "r": r}); show({"r|x|": r * np.clip(np.abs(x), 0, 5), "r": r}); show({"r|ls|": r * np.abs(ls), "r ls": r * ls, "r*vol": r * np.log(np.clip(ev, .05, 20)), "r": r})
    E2 = (0, .05, .1, .2, .3, .5, 9); C = [clip(np.where(U, r * ((np.abs(ls) >= lo) & (np.abs(ls) < hi)), 0), U) for lo, hi in zip(E2[:-1], E2[1:])]
    for h in (1, 5, 10, 20): w, s = multi(C, 1, h, U, h + 5); print(f"d{h:2d} response by |log size step| {E2}: " + "  ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(w, s)), flush=True)
