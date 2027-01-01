"""Funding as a feedback controller with a dead band: inside it every coin is charged the same 0.01%, whatever its gap to spot. Does the hidden gap still push the price? And what happens when the controller is at its limit? 2020-2022 only, entry one bar late, costs charged."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    sys.argv = ["x", "9"]; from cc2 import *
dead = (fx - 1e-4).abs() < 1e-7; yr = pd.to_datetime(T, unit="ms").year; print("share of live coin-bars in the dead band by year", (dead & L).sum(axis=1).groupby(yr).sum().div(L.sum(axis=1).groupby(yr).sum()).round(3).to_dict()); q = fx.where(L).stack(); print("funding per 8 h in %, quantiles", (q.quantile([.001, .01, .05, .25, .5, .75, .95, .99, .999]) * 100).round(3).to_dict(), "| most common extremes", (q[q.abs() > .003].round(5).value_counts().head(6)).to_dict())
b0 = b - b.where(L).median(axis=1).to_numpy()[:, None]; d3 = dead & dead.shift(1, fill_value=False) & dead.shift(2, fill_value=False)
def sub(x, M, h, lag=1, lab=""):
    M = M & L; x = x.where(M); ok = M.sum(axis=1) >= 10; w = (x.rank(axis=1, pct=True) - .5).where(ok, axis=0) / sd; w = rk(w).fillna(0); w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0).rolling(h, min_periods=1).mean().shift(lag).fillna(0); w = w[w.index >= A0]; p = (w.shift(1) * E.reindex(w.index)).sum(axis=1); u = -(w.shift(1) * F.reindex(w.index).fillna(0)).sum(axis=1); c = (w.diff().abs() * cost.reindex(w.index).fillna(13e-4)).sum(axis=1).shift(1).fillna(0); i = pd.to_datetime(w.index, unit="ms"); p, u, c = (a.set_axis(i) for a in (p, u, c)); print(f"{lab:46s} hold {h:2d}: price {s(p):+.2f} gross {s(p + u):+.2f} net {s(p + u - c):+.2f} [{half(p + u - c)}] coins {M.sum(axis=1)[ok].median():.0f}")
for h in (3, 9, 21):
    for nm, x in {"gap now": -b0, "gap, 1-day mean": -b0.rolling(3).mean(), "gap, 3-day mean": -b0.rolling(9, min_periods=5).mean(), "gap, 7-day mean": -b0.rolling(21, min_periods=10).mean()}.items(): sub(x, dead, h, lab="dead band, " + nm)
for h in (9, 21): sub(-b0.rolling(9, min_periods=5).mean(), d3, h, lab="dead band 3 payments running, 3-day gap"); sub(-b0.rolling(9, min_periods=5).mean(), ~dead, h, lab="outside dead band, 3-day gap"); sub(-fx, ~dead, h, lab="outside dead band, funding"); sub(-fx.rolling(3).sum(), ~dead | dead, h, lab="KNOWN carry, all coins, 1-day funding")
print("after extreme funding: mean move against the market over the next bars, in % (t by day), by sign"); Rm = R.sub(m, axis=0)
for lo_, hi_ in ((-9, -.005), (-.005, -.002), (-.002, -.0005), (-.0005, 0), (.0003, .0005), (.0005, .001), (.001, .002), (.002, 9)):
    M = (fx > lo_) & (fx <= hi_) & L; o = []
    for k in (1, 3, 9, 21): z = Rm.shift(-1).rolling(k).sum().shift(-k).where(M); d_ = z.stack(); a = d_.groupby(d_.index.get_level_values(0) // (H8 * max(k, 3))).mean(); o.append(f"{k}: {d_.mean() * 100:+.2f} ({a.mean() / a.std() * len(a) ** .5:+.1f})")
    print(f"  funding {lo_ * 100:+.2f} to {hi_ * 100:+.2f}%: n {int(M.sum().sum())} | " + " | ".join(o))
