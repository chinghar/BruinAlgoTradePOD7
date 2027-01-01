"""Clip and dead zone of the arm: small arms cost more than they pay, huge arms do not close fully. Earlier days D1, today D3, half-life 10."""
import sys
from dpan import *
V = arms(); c0 = float(sys.argv[1]); mm = lambda x: (x - np.nanmedian(np.where(ok & np.isfinite(x), x, np.nan), 1, keepdims=True))
def f(x, d, c): x = np.where(ok & np.isfinite(x), x / sd, np.nan); x = np.nan_to_num(mm(x)); y = np.sign(x) * np.clip(np.abs(x) - d, 0, c - d); return y - (y * ok).sum(1, keepdims=True) / np.maximum(ok.sum(1, keepdims=True), 1) * ok
a = .5 ** .1
for d in (0., .02, .04):
    A1, A3 = f(V["D1"], d, c0), f(V["D3"], d, c0); L = np.vstack([np.zeros((1, N)), a * decay(A1, 10)[:-1]]) + A3; W = target(L)
    for band in (.25, .5): print(f"clip {c0:.2f} dead zone {d:.2f} band {band}", line(trade(W, "close", band=band)), flush=True)
