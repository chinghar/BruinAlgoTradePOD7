"""Closing law by size of the arm: average later move against average arm, signed so that the arm is positive. Daily files, 2005-2012."""
from dpan import *
V = arms(); U = ok & (yr >= 2005)[:, None]
for key in ("D3", "D1"):
    x = np.where(np.isfinite(V[key]), V[key] / sd, 0); x = x - np.nanmedian(np.where(U, x, np.nan), 1, keepdims=True); W = U & np.isfinite(V[key]); ed = [.01, .02, .04, .07, .1, .15, .25, .4, .8, 3]
    fw = {h: np.vstack([cs[h:] - cs[:-h], np.full((h, N), np.nan)]) for h in (1, 5, 10, 20)}; fw = {h: f - np.nanmean(np.where(W, f, np.nan), 1, keepdims=True) for h, f in fw.items()}
    for a, b in zip(ed, ed[1:]):
        m = W & (np.abs(x) > a) & (np.abs(x) <= b); s_g = np.sign(x[m]); arm_ = np.abs(x[m]).mean(); day_ = np.nonzero(m)[0]; out = []
        for h, f in fw.items():
            y = s_g * f[m]; g2 = pd.Series(y).groupby(day_).agg(["sum", "count"]); mu = np.nansum(y) / np.isfinite(y).sum(); e = (g2["sum"] - mu * g2["count"]).reindex(range(T), fill_value=0).to_numpy(); L = h + 4; se = np.sqrt((e ** 2).sum() + 2 * sum((1 - k / (L + 1)) * (e[k:] * e[:-k]).sum() for k in range(1, L + 1))) / m.sum(); out.append(f"d{h} {mu / arm_:5.2f}±{se / arm_:.2f} ({mu * 100:5.1f}%)")
        print(f"{key} |arm| {a:.2f}-{b:.2f} n {m.sum():7d} a day {m.sum() / 2014:6.1f} mean {arm_:.3f}  long {np.mean(s_g > 0):.2f}  ", "  ".join(out), flush=True)
