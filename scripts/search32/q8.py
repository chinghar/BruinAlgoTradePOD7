"""Same walk-forward forecasts, trades now chosen with an expected hedging cost (stock price over premium times the usual delta turnover for the days left, from past years)."""
from q1 import *
Z["y"], Z["sc"] = Z.y20, Z.sc20; ty = pd.DatetimeIndex(Z.fri).year.to_numpy(); u = (Z.sc / Z.lev).to_numpy(); ex = np.full(len(Z), np.nan)
for y in range(1999, 2013): k = ty < y; g = pd.Series(u[k]).groupby(Z.n.to_numpy()[k]).mean(); ex[ty == y] = g.reindex(Z.n.to_numpy()[ty == y]).fillna(g.mean()).to_numpy()
Z["sx"] = ex * Z.lev
def book2(z, f, frac=.5, hb=1.0, cap=.05, k=1.0, floor=5, hs_known=True):
    """As book(), selection on expected cost, realised cost charged."""
    q = pd.DataFrame({"t": z.t.to_numpy(), "fri": z.fri.to_numpy(), "f": np.asarray(f, float), "cx": frac * z.hs.to_numpy() + hb * z.sx.to_numpy(), "c": frac * z.hs.to_numpy() + hb * z.sc.to_numpy(), "y": z.y.to_numpy(float), "m": .2 * z.lev.to_numpy()})
    q["f"] -= q.groupby("t").f.transform("mean"); q["w"] = np.sign(q.f) * (q.f.abs() - k * q.cx).clip(lower=0); q = q[q.w != 0]; q["s"] = q.w > 0; q["a"] = q.w.abs(); n_ = q.groupby(["t", "s"]).a.transform("size"); q = q[n_ >= floor]
    for _ in range(8): q["a"] = (q.a / q.groupby(["t", "s"]).a.transform("sum")); q["a"] = np.minimum(q.a, np.maximum(cap, 1 / q.groupby(["t", "s"]).a.transform("size")))
    q["a"] /= q.groupby(["t", "s"]).a.transform("sum"); q["g"] = np.where(q.s, 1, -1) * q.a * q.y; q["co"] = q.a * q.c; q["k"] = np.where(q.s, 0, q.a * q.m); q["gl"] = np.where(q.s, q.a * q.y, 0); d = q.groupby("t").agg(fri=("fri", "first"), g=("g", "sum"), gl=("gl", "sum"), co=("co", "sum"), k=("k", "sum"), n=("a", "size"), sides=("s", "nunique")); d.loc[d.sides < 2, ["g", "co", "gl"]] = 0
    for c in ("g", "co", "gl"): d[c] /= 1 + d.k
    days = z.groupby("fri").t.nunique(); o = d.groupby("fri").agg(g=("g", "sum"), gl=("gl", "sum"), co=("co", "sum"), n=("n", "mean"), k=("k", "mean")).reindex(days.index).fillna(0); o["gross"], o["net"], o["long"], o["short"] = o.g / days, (o.g - o.co) / days, o.gl / days, (o.g - o.gl) / days; return o
def rows2(lab, pr, m=.6, k=1.0): v = np.isfinite(pr); q = Z[v]; o = [book2(q, m * pr[v], fr, hb, k=k) for fr, hb in ((.5, 1), (1, 1), (1, 2))]; l = o[0].net[o[0].index.year >= 2008]; print(f"{lab:22s} gross {sh(o[0].gross):.2f} net {sh(o[0].net):.2f} full {sh(o[1].net):.2f} doubled {sh(o[2].net):.2f} | net 2008-12 {sh(l):.2f} n {o[0].n.mean():.0f}", {y: round(x * 100) for y, x in o[0].net.groupby(o[0].index.year).sum().items()}, flush=True); return o
if __name__ == "__main__":
    K = np.load(H / "q7.npz")
    for f in K.files: o = rows2(f, K[f])
    o = rows2("seven_8 again", K["seven_8"]); print("long and short side, sum a year", (o[0].groupby(o[0].index.year)[["long", "short", "co"]].sum() * 100).round(0).T.to_string()); print("capital per $1+$1", round(1 + o[0].k.mean(), 2), "vol a year", round(o[0].net.std() * 12 ** .5, 3), "worst cycle", o[0].net.min().round(3), "skew", round(o[0].net.skew(), 2)); print("straddle returns", Z.y.describe(percentiles=[.001, .01, .5, .99, .999]).round(2).to_dict())
