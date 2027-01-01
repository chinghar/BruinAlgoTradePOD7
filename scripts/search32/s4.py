"""Confounders (big moves, clumpy days, volume and count of the hour), the shape (Adler locking: sqrt(step^2 - K^2)), and other clocks (peers)."""
from s3 import *
B_ = r.shape[2]; en, ev = n / np.maximum(n.sum(2, keepdims=True), 1), v / np.maximum(v.sum(2, keepdims=True), 1); sdd = sd[days][:, :, None]; cbar = c.mean(2); show({"rw": rw, "day": day, "r|r|": (r * np.minimum(np.abs(r) / sdd, 2)).sum(2)}, hs=(1, 5)); show({"rw": rw, "day x clump": day * cbar, "day": day}, hs=(1, 5)); show({"within day": (r * (c - cbar[:, :, None])).sum(2), "day x clump": day * cbar, "day": day}, hs=(1, 5))
Z_ = lambda y: np.nan_to_num((y - mean(y)) / np.sqrt(mean((y - mean(y)) ** 2))); show({"rw": rw, "r x volume of hour": (r * ad(ev - mean(ev)) * B_).sum(2), "r x trades of hour": (r * ad(en - mean(en)) * B_).sum(2), "r x |odd volume|": (r * ad(np.abs(ev - mean(ev)) * B_)).sum(2), "r x |odd trades|": (r * ad(np.abs(en - mean(en)) * B_)).sum(2), "day": day}, hs=(1, 5))
print("shape: t of each form next to the day's move (d1, d5)")
def tt(y):
    o_ = []
    for h in (1, 5): C = [clip(up(y), U), clip(up(day), U)]; w, s = multi(C, 1, h, U, max(1, int(h * len(days) / (np.ptp(days) + 1)) + 2)); o_.append(f"{w[0]:.3f} t {w[0] / s[0]:.2f} size {w[0] * C[0][U].std() * 100:.2f}")
    return " | ".join(o_)
print("linear |step|", tt(rw)); print("step^2", tt((r * c * c).sum(2))); print("root |step|", tt((r * np.sqrt(c)).sum(2)))
for K in (.1, .2, .3, .45, .6): print(f"Adler K={K}", tt((r * np.sqrt(np.maximum(c * c - K * K, 0))).sum(2)), "  excess over K", tt((r * np.maximum(c - K, 0)).sum(2)), flush=True)
ge = np.full((len(days), N, x.shape[2]), np.nan, "float32"); gn = ge.copy()
for g_ in range(ind.max() + 1):
    k = np.flatnonzero(ind == g_)
    if len(k) < 6: continue
    m_ = ud[:, k][:, :, None]; q = np.maximum(m_.sum(1, keepdims=True) - m_, 1); ge[:, k] = (np.where(m_, ev[:, k], 0).sum(1, keepdims=True) - np.where(m_, ev[:, k], 0)) / q; gn[:, k] = (np.where(m_, en[:, k], 0).sum(1, keepdims=True) - np.where(m_, en[:, k], 0)) / q
pv, pn = np.nan_to_num(ev - ge) * B_, np.nan_to_num(en - gn) * B_; show({"rw": rw, "share clock against peers": (r * ad(np.abs(pv))).sum(2), "trade clock against peers": (r * ad(np.abs(pn))).sum(2), "day": day}, hs=(1, 5))
