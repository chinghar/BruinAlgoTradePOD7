"""The slip on the stock's own move: today's move and later returns both less industry, size, momentum, volatility and beta. Ten groups by clock distance, controls, horizons."""
from s7 import *
from neut import resid, ncs, beta_
def nmulti(xs, a, b, v0, L):
    Yy = np.zeros((T, N)); Yy[:T - b] = ncs[b:] - ncs[a - 1:T - b + a - 1]; v_ = v0.copy(); v_[T - b:] = False; m = np.maximum(v_.sum(1, keepdims=True), 1); Q = [np.where(v_, x_ - np.where(v_, x_, 0).sum(1, keepdims=True) / m, 0) for x_ in xs]; A = np.array([[(p * q).sum() for q in Q] for p in Q]); w = np.linalg.solve(A, np.array([(p * Yy).sum() for p in Q])); e = np.where(v_, Yy - sum(c_ * q for c_, q in zip(w, Q)), 0); Sg = np.stack([(q * e).sum(1) for q in Q], 1); Sg = Sg[v_.any(1)]; O_ = Sg.T @ Sg + sum((1 - h / (L + 1)) * (Sg[h:].T @ Sg[:-h] + Sg[:-h].T @ Sg[h:]) for h in range(1, L + 1)); Mi = np.linalg.inv(A); return w, np.sqrt(np.diag(Mi @ O_ @ Mi))
sdd = sd[days]; own = np.stack([resid(np.where(w_[i], np.clip(day[i] / sdd[i], -6, 6), np.nan), t) for i, t in enumerate(days)]); own = np.nan_to_num(own); d60 = D_["|step| blocks of 60 min"]; zs = lambda q_: np.nan_to_num((q_ - mean(q_)) / np.sqrt(mean((q_ - mean(q_)) ** 2)))
def go(X, hs=((1, 1), (1, 5), (1, 10)), lab="", u=None):
    u = U if u is None else u; C = [up(np.where(u[days], y, 0)) for y in X.values()]
    for a, b in hs: w, s = nmulti(C, a, b, u, max(1, int(b * dens) + 2)); print(f"{lab:10s}d{a}-{b} " + "  ".join(f"{k} {p:.3f} (t {p / q:.1f}, {p * c_[u].std() * 100:.2f})" for k, p, q, c_ in zip(X, w, s, C)), flush=True)
if __name__ == "__main__":
    print("days", len(days), "own move std", own[w_].std().round(3), "raw", np.clip(day / sdd, -6, 6)[w_].std().round(3)); go({"own x D": own * d60, "own": own}, hs=((1, 1), (2, 5), (6, 10), (1, 5), (1, 10), (1, 20)))
    go({"own x logD": own * zs(np.log(np.maximum(d60, 1e-4))), "own": own}); go({"own x D30": own * D_["|step| blocks of 30 min"], "own": own}); go({"own x gap": own * D_["phase gap, mean"], "own": own})
    dz = np.where(w_, d60, np.nan); E_2 = np.nanquantile(dz, np.arange(1, 10) / 10, axis=1)[:, :, None]; g10 = (dz[None] > E_2).sum(0); C = [up(np.where(w_ & (g10 == g_), own, 0)) for g_ in range(10)]
    for h in (1, 5, 10): w, s = nmulti(C, 1, h, U, max(1, int(h * dens) + 2)); print(f"d{h:2d} by distance: " + " ".join(f"{a:+.3f}" for a in w) + "   se " + " ".join(f"{b:.3f}" for b in s), flush=True)
    tr = {"trades": np.log(np.maximum(n.sum(2), 1)), "shares": np.log(np.maximum(v.sum(2), 1)), "adv": np.log(adv[days]), "sd": np.log(sdd), "price": np.log(np.maximum(px[days], 1))}; go({"own x logD": own * zs(np.log(np.maximum(d60, 1e-4))), **{f"own x {k}": own * zs(y) for k, y in tr.items()}, "own": own})
    mkt = np.where(w_, day / sdd, 0) - own; go({"own x D": own * d60, "own": own, "market part x D": mkt * d60, "market part": mkt})
