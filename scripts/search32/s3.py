"""The slip part with every hour's own move in the regression, with the average step profile of each hour taken out, and with other clocks (peers, market)."""
from cube import *
M = get(); days = np.flatnonzero(np.asarray(M["n"][:, :, 5]).any(1)); r, x, n, v, lp, full = moves(M, days); U = np.zeros((T, N), bool); U[days] = full; U &= ok & np.isfinite(sd); ud = U[days]
def up(y): a = np.full((T, N), np.nan, "float32"); a[days] = y; return a
def show(X, hs=(1, 5, 10), lab="", u=None):
    u = U if u is None else u; C = {k: clip(up(y), u) for k, y in X.items()}; dens = len(days) / (np.ptp(days) + 1)
    for h in hs: w, s = multi(list(C.values()), 1, h, u, max(1, int(h * dens) + 2)); print(f"{lab:8s}d{h:2d} " + "  ".join(f"{k} {p:.3f} (t {p / q:.1f}, {p * C[k][u].std() * 100:.2f})" for k, p, q in zip(C, w, s)), flush=True)
ad = lambda y: .5 * (y[:, :, :-1] + y[:, :, 1:]); ax = np.abs(x); c = ad(ax); rw = (r * c).sum(2); day = r.sum(2); hr = {f"h{b}": r[:, :, b] for b in range(r.shape[2])}; w_ = ud[:, :, None]; mean = lambda y: np.where(w_, y, 0).sum(1, keepdims=True) / np.maximum(w_.sum(1, keepdims=True), 1)
if __name__ == "__main__":
    print("days", len(days), "stock-days", int(U.sum()), "mean |step| by block", np.round([ax[:, :, b][ud].mean() for b in range(x.shape[2])], 3), "mean step", np.round([x[:, :, b][ud].mean() for b in range(x.shape[2])], 3))
    show({"rw": rw, "day": day}); show({"rw": rw, **hr}); xd = x - mean(x); cd = ad(np.abs(xd)); show({"rw, step less hour mean": (r * cd).sum(2), **hr}, hs=(1, 5)); show({"rw less hour mean of |step|": (r * (c - mean(c))).sum(2), **hr}, hs=(1, 5))
    for b in range(r.shape[2]): show({f"move {b} x step": r[:, :, b] * c[:, :, b], f"move {b}": r[:, :, b]}, hs=(1, 5), lab=f"b{b}")
