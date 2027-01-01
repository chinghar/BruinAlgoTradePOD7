"""Tilt pooled over the past K days: forecast and book. Days not pulled count as no data."""
import sys
from dm1 import *
from w4 import factors
def rs(a, K): c = np.cumsum(a, 0); return c - np.vstack([np.zeros((K, N)), c[:-K]])
def pooled(K, tag="c", hl=None):
    q = (lambda a: rs(a, K)) if hl is None else (lambda a: decay(a, hl)); ns, nb, zs, zb = (q(A[f"{k}{c}{tag}"]) for k, c in (("n", 1), ("n", 2), ("z", 1), ("z", 2))); zb = nb - zb; return ns, nb, zs / np.maximum(ns, 1e-9) - zb / np.maximum(nb, 1e-9), (nb - ns) / np.maximum(nb + ns, 1e-9)
def nz(x, U): y = np.where(U & np.isfinite(x), x, np.nan); y = y - np.nanmean(y, 1, keepdims=True); y = y / np.nanstd(y); return np.nan_to_num(np.clip(y, -4, 4)) * U
if __name__ == "__main__":
    t0, t1 = days[0], days[-1]; span = np.zeros((T, 1), bool); span[t0 + 20:t1 + 1] = True; print("pulled", len(days), "of", t1 - t0 + 1, D[t0].date(), D[t1].date())
    for K in (5, 10, 20, 40):
        ns, nb, tl, im = pooled(K); U = ok & span & (ns >= 50) & (nb >= 50)
        for lab, x in (("tilt", tl), ("imbalance", im)): y = nz(x, U); print(f"   K {K:2d} {lab:10s} n/day {U[span[:, 0]].sum(1).mean():5.0f}", "  ".join((lambda w, s: "d%d-%d %6.2f (t %4.1f)" % (a, b, w[0] * 100, w[0] / s[0]))(*multi([y], a, b, U, b + 5)) for a, b in ((1, 1), (2, 5), (6, 10), (11, 20), (1, 10), (1, 20))), flush=True)
    c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.); cut = D[t0 + 20]
    for K in (10, 20, 40):
        ns, nb, tl, im = pooled(K); U = ok & span & (ns >= 50) & (nb >= 50); y = nz(tl, U); o = trade(target(y, size=1 / rc))[cut:D[t1]]; print(f"   book K {K} tilt", line(o), flush=True); o = trade(target(nz(im, U), size=1 / rc))[cut:D[t1]]; print(f"   book K {K} imbalance", line(o), flush=True)
