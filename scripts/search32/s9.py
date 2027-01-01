"""Daily book on the gap-free stretch. Signals at 15:40, trades at the close, all costs, $10M. Own move, common move, each times the clock distance; against plain reversal and against other traits in place of D."""
import sys
from s8 import *
a0, a1 = D.searchsorted(pd.Timestamp(sys.argv[1])), D.searchsorted(pd.Timestamp(sys.argv[2])); have = np.zeros(T, bool); have[days] = True; print("days in window", have[a0:a1].sum(), "of", a1 - a0)
c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.); win = slice(D[a0 + 15], D[a1 - 1])
def full_(y): a = np.zeros((T, N)); a[days] = np.where(w_, y, 0); return a
def sub(L, **kw):
    L = L.copy(); L[:a0] = 0; L[a1:] = 0; W = target(L[a0:a1 + 1] if False else L, size=1 / rc); return trade(W, **kw)[win]
com = np.where(w_, np.clip(day / sdd, -6, 6), 0) - own; dd = d60 - mean(d60); ld = zs(np.log(np.maximum(d60, 1e-4))); lt = -zs(np.log(np.maximum(n.sum(2), 1))); lsz = -zs(np.log(cap[days]))
if __name__ == "__main__":
    X = {"own x (D - K)": own * (d60 - .25), "common x D": com * dd, "both": own * (d60 - .25) + 1.5 * com * dd, "common x logD": com * ld, "common x few trades": com * lt, "common x small": com * lsz, "plain reversal": -own}
    for k, y in X.items():
        Ly = full_(y)
        for hl in (2, 5, 10): o = sub(decay(Ly, hl)); print(f"{k:22s} hl {hl:2d}", line(o), " no impact", s_(sub(decay(Ly, hl), capital=1.).net), flush=True)
