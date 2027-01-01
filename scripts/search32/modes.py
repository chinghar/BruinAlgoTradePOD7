"""Collective modes of the stock network, re-estimated each month on the past 250 days, and portfolios with those modes removed."""
from dpan import *
import openbk
mon = D.to_period("M"); st = np.flatnonzero(np.r_[True, mon[1:] != mon[:-1]]); Rx = np.clip(n + dd, -.15, .15); Rx = np.where(np.isfinite(Rx), Rx, 0)
def modes(K):
    """exposures[t] as list: for each month start, the stocks' loadings on the K strongest modes"""
    L = {}
    for a, b in zip(st, np.r_[st[1:], T]):
        if a < 120: continue
        c = np.flatnonzero(ok[max(a - 21, 0):b].any(0)); e = Rx[max(a - 250, 0):a][:, c]; e = e - e.mean(1, keepdims=True); e = (e - e.mean(0)) / np.maximum(e.std(0), 1e-4); u, s, vt = np.linalg.svd(e, full_matrices=False); F = np.zeros((N, K)); F[c] = vt[:K].T * np.maximum(Rx[max(a - 250, 0):a][:, c].std(0), 1e-4)[:, None]; L[a] = (b, F)
    return L
def target2(L_, M, gross=2.0, cap=.02, iters=3):
    """position ~ signal / variance-free size, orthogonal to style, industry and network modes"""
    W = np.where(ok & np.isfinite(sd), L_ / sd, 0); act = ok & np.isfinite(sd); ni = ind.max() + 1
    for a, (b, F) in M.items():
        for t in range(a, b):
            j = np.flatnonzero(act[t])
            if len(j) < 100: W[t] = 0; continue
            X = np.c_[E_[t, j], F[j]]; w = 1.0; z_ = W[t, j]
            for _ in range(iters): z_ = z_ - X @ np.linalg.lstsq(X, z_, rcond=None)[0]; z_ = np.clip(z_ / max(np.abs(z_).sum(), 1e-9) * gross, -cap, cap)
            W[t] = 0; W[t, j] = z_
    W[:min(M)] = 0; return W
if __name__ == "__main__":
    import sys; V = arms(); q = z(np.clip(V["D3"] / sd, -1.5, 1.5)); L1 = decay(q, 10); print("style and industry only", line(trade(target(L1), "close")), flush=True)
    for K in [int(k) for k in sys.argv[1:]]: o = trade(target2(L1, modes(K)), "close"); print(f"with {K} modes removed   ", line(o), "vol", round(o.net.std() * 252 ** .5, 4), flush=True)
