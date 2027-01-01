"""Trapped crowd: funding shows which side is crowded (positive = longs), the price against the crowd's average entry shows whether that side is losing. Forced exit predicts: carry works where the crowd is under water, not where it is winning. 2020-2022 only, one bar late, costs charged."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    sys.argv = ["x", "9"]; from cc2 import *
ff = fx.rolling(3).mean() - 1e-4; ff = ff.where(ff.abs() > 5e-6, 0); lp = np.log(P)
def entry(days): a = 1 - .5 ** (1 / (3 * days)); v = Q.fillna(0); nu = (v * lp.fillna(0)).ewm(alpha=a, adjust=True).mean(); de = v.where(lp.notna(), 0).ewm(alpha=a, adjust=True).mean(); return nu / de
def book2(x, h, lag=1, lab="", show=True):
    w = x.where(L) / sd; w = w.where(x.where(L).notna()); w = rk(w).fillna(0); w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0).rolling(h, min_periods=1).mean().shift(lag).fillna(0); w = w[w.index >= A0]; p = (w.shift(1) * E.reindex(w.index)).sum(axis=1); u = -(w.shift(1) * F.reindex(w.index).fillna(0)).sum(axis=1); c = (w.diff().abs() * cost.reindex(w.index).fillna(13e-4)).sum(axis=1).shift(1).fillna(0); i = pd.to_datetime(w.index, unit="ms"); p, u, c = (a.set_axis(i) for a in (p, u, c))
    if show: print(f"{lab:52s} hold {h:2d}: price {s(p):+.2f} gross {s(p + u):+.2f} net {s(p + u - c):+.2f} [{half(p + u - c)}]")
    return p + u - c
squash = lambda x: np.tanh(x / x.where(L).stack().abs().quantile(.9)); fs = squash(ff)
for d_ in (3, 10, 30):
    g = lp - entry(d_); lose = (np.sign(ff) * g) < 0; depth = (-(np.sign(ff) * g) / (sd * (3 * d_) ** .5)).clip(-2, 2); print(f"-- entry memory {d_} days: share of crowded coin-bars where the crowd loses {(lose & L & (ff != 0)).sum().sum() / (L & (ff != 0)).sum().sum():.2f}")
    for h in (9, 21): book2(-fs, h, lab="  carry, all") if d_ == 3 else None; book2(-fs.where(lose, 0), h, lab="  carry where the crowd loses"); book2(-fs.where(~lose, 0), h, lab="  carry where the crowd wins"); book2(-fs * depth.clip(lower=0), h, lab="  carry times depth of loss")
print("-- cells: next 3 days against the market in %, by funding and by the crowd's gain (10-day entry), t by 3-day block"); g = (lp - entry(10)) / (sd * 30 ** .5); Rm = R.sub(m, axis=0); y9 = Rm.shift(-1).rolling(9).sum().shift(-9); fb = [(-1, -.003), (-.003, -.0005), (-.0005, -.00005), (-.00005, .00005), (.00005, .0005), (.0005, .0015), (.0015, 1)]
for a, b_ in fb:
    o = []
    for lo_, hi_ in ((-99, -1), (-1, -.3), (-.3, .3), (.3, 1), (1, 99)): z = y9.where(L & (ff > a) & (ff <= b_) & (g > lo_) & (g <= hi_)).stack(); q = z.groupby(z.index.get_level_values(0) // (H8 * 9)).mean(); o.append(f"{z.mean() * 100:+6.2f} ({q.mean() / q.std() * len(q) ** .5:+.1f}, {len(z)})")
    print(f"  excess funding {a * 100:+7.3f} to {b_ * 100:+7.3f}%: " + "  ".join(o))
