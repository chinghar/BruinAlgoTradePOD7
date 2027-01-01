"""Which distance between the two clocks, and which move? Forms of D and of the move, on all days on disk. t of (move x D) next to the move, to day 1 and day 5."""
from cube import *
M = get(); days = np.flatnonzero(np.asarray(M["n"][:, :, 5]).any(1)); P_ = {q: moves(M, days, q) for q in (1, 2, 3, 6)}; r, x, n, v, lp, full = P_[2]; U = np.zeros((T, N), bool); U[days] = full; U &= ok & np.isfinite(sd); ud = U[days]; w_ = ud
def up(y): a = np.full((T, N), np.nan, "float32"); a[days] = y; return a
mean = lambda y: np.where(w_, y, 0).sum(1, keepdims=True) / np.maximum(w_.sum(1, keepdims=True), 1); day = lp[:, :, -1] - lp[:, :, 0]; dens = len(days) / (np.ptp(days) + 1)
def im(y):
    o = np.zeros_like(y)
    for g_ in range(ind.max() + 1): k = np.flatnonzero(ind == g_); m_ = w_[:, k]; o[:, k] = np.where(m_, y[:, k], 0).sum(1, keepdims=True) / np.maximum(m_.sum(1, keepdims=True), 1)
    return o
def tt(y, m, hs=(1, 5)):
    o_ = []
    for h in hs: C = [clip(up(y), U), clip(up(m), U)]; w, s = multi(C, 1, h, U, max(1, int(h * dens) + 2)); o_.append(f"{w[0]:.3f} t {w[0] / s[0]:5.2f} size {w[0] * C[0][U].std() * 100:5.2f} move {w[1] * C[1][U].std() * 100:6.2f}")
    return " | ".join(o_)
D_ = {f"|step| blocks of {30 * q} min": np.abs(P_[q][1]).mean(2) for q in (1, 2, 3, 6)}; e1, e2 = v / np.maximum(v.sum(2, keepdims=True), 1), n / np.maximum(n.sum(2, keepdims=True), 1); cu = np.cumsum(e1 - e2, 2); D_["phase gap, mean"] = np.abs(cu).mean(2); D_["phase gap, largest"] = np.abs(cu).max(2); D_["step squared, root"] = np.sqrt((x ** 2).mean(2)); D_["Hellinger"] = np.sqrt(np.maximum(1 - np.sqrt(e1 * e2).sum(2), 0)); D_["log distance (KL)"] = np.where(e2 > 0, e1 * np.log(np.maximum(e1, 1e-9) / np.maximum(e2, 1e-9)), 0).sum(2)
if __name__ == "__main__":
    print("days", len(days), "stock-days", int(U.sum())); mr = day - mean(day); mi = day - im(day)
    for k, d in D_.items(): print(f"{k:26s}", tt(day * d, day), " log D:", tt(day * np.log(np.maximum(d, 1e-4)), day, (1,)), flush=True)
    d = D_["|step| blocks of 60 min"]
    for k, m in (("move against the market", mr), ("move against the industry", mi), ("market's move", day - mr), ("industry less market", mr - mi)): print(f"{k:26s}", tt(m * d, m), flush=True)
    b1 = np.log(np.maximum(d, 1e-4)); Xc = np.stack([np.ones_like(b1)] + [np.where(w_, q_, 0) for q_ in (np.log(np.maximum(n.sum(2), 1)), np.log(np.maximum(v.sum(2), 1)), np.log(adv[days]), np.log(sd[days]), np.log(np.maximum(px[days], 1)))], -1); Xc = np.nan_to_num(Xc); fit = np.zeros_like(b1)
    for i in range(len(days)): j = w_[i]; co = np.linalg.lstsq(Xc[i][j], b1[i][j], rcond=None)[0]; fit[i] = Xc[i] @ co
    res = b1 - fit; zs = lambda q_: np.nan_to_num((q_ - mean(q_)) / np.sqrt(mean((q_ - mean(q_)) ** 2)))
    for h in (1, 5): C = [clip(up(mi * zs(q_)), U) for q_ in (res, fit)] + [clip(up(mi), U)]; w, s = multi(C, 1, h, U, max(1, int(h * dens) + 2)); print(f"d{h} distance beyond what trades, volume, volatility and price imply: {w[0] * C[0][U].std() * 100:.2f} (t {w[0] / s[0]:.1f})   implied part: {w[1] * C[1][U].std() * 100:.2f} (t {w[1] / s[1]:.1f})   R2 of the implied part {1 - np.var(res[w_]) / np.var(b1[w_]):.2f}", flush=True)
