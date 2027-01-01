"""Clamp and release: does the gap to peers built up at a strike spring back after the options are gone? 1998-2012."""
import numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).parent; L = lambda n: pd.read_parquet(O / f"{n}.parquet").astype("float32"); r, g, me, prc, dv = L("r"), L("gap"), L("me"), L("prc"), L("dv"); D, I = r.index, r.columns
adv = dv.rolling(21, min_periods=12).mean().shift(1); sd = g.rolling(60, min_periods=40).std().shift(1).clip(lower=.005); tot = r.rolling(60, min_periods=40).std().shift(1).clip(lower=.005)
l = pd.read_parquet(O / "pin/link.parquet").dropna(subset=["permno"]); l = l[l.score <= 2].sort_values("score"); q = pd.concat([pd.read_parquet(O / f"pin/{y}.parquet") for y in range(1998, 2013)])
q = q.merge(l, on="secid"); q = q[(q.date >= pd.to_datetime(q.sdate)) & (q.date <= pd.to_datetime(q.edate))]; q["permno"] = q.permno.astype(int); q["date"] = pd.to_datetime(q.date); q = q[q.permno.isin(I)].drop_duplicates(["permno", "date", "k"])
pos = {d: i for i, d in enumerate(D)}; q["t"] = q.date.map(pos); q = q.dropna(subset=["t"]); q["t"] = q.t.astype(int) + 1; q = q[q.t < len(D) - 12]; fri = D[q.t]; q = q[(pd.DatetimeIndex(fri).dayofweek == 4)]
c = {n: x.values for n, x in (("g", g), ("prc", prc), ("sd", sd), ("tot", tot), ("adv", adv), ("me", me))}; j = I.get_indexer(q.permno); t = q.t.values
P0, P1, s = c["prc"][t - 1, j], c["prc"][t, j], c["tot"][t, j]; d1 = lambda P: np.exp(-.5 * (np.log(P / q.k.values) / s) ** 2) / (s * 2.507)          # gamma of a one-day option, per unit of price
oi = (q.oic + q.oip).values * 100; q["stiff"] = oi * d1(P0) * P0 * .01 / (c["adv"][t, j] * 1e6)                                                       # hedge trade for a 1% move / daily volume
q["at"] = np.abs(P1 / q.k.values - 1); q["w"] = oi * d1(P1) * P1 * .01 / (c["adv"][t, j] * 1e6)
e = q.groupby(["t", "permno"]).agg(stiff=("stiff", "sum"), at=("at", "min"), w=("w", "sum")).reset_index(); print("stock-expiries", len(e), "expiry days", e.t.nunique(), "| stiffness quantiles", e.stiff.quantile([.5, .8, .9, .95, .99]).round(3).tolist())
G = np.nan_to_num(c["g"]).cumsum(0); T = np.arange(len(D)); rows = []
fr = np.flatnonzero(D.dayofweek == 4); fr = fr[(fr > 320) & (fr < len(D) - 12)]; exd = set(e.t)
j = I.get_indexer(e.permno); t = e.t.values
for h in (1, 2, 3, 5, 10): e[f"y{h}"] = (G[t + h, j] - G[t, j]) / c["sd"][t, j]
e["d1"], e["d3"], e["d5"] = ((G[t, j] - G[t - k, j]) / c["sd"][t, j] for k in (1, 3, 5)); e = e[np.isfinite(c["g"][t, j]) & (c["adv"][t, j] > 10)]; e = e.replace([np.inf, -np.inf], np.nan).dropna()
for c_ in [x for x in e if x[0] in "yd"]: e[c_] = e[c_].clip(-5, 5)
def fm(e, x, y):
    b = e.groupby("t").apply(lambda a: np.cov(a[x], a[y])[0, 1] / a[x].var() if len(a) > 40 else np.nan).dropna(); return f"{b.mean():6.3f} ({b.mean() / b.std() * len(b) ** .5:4.1f})"
for lab, a in (("all", e), ("stiff top 20%", e[e.stiff > e.groupby("t").stiff.transform(lambda x: x.quantile(.8))]), ("stiff bottom 50%", e[e.stiff < e.groupby("t").stiff.transform("median")]), ("close within 0.3% of a strike", e[e["at"] < .003]), ("close >1% from any strike", e[e["at"] > .01]), ("stiff top 20% and at strike", e[(e.stiff > e.groupby("t").stiff.transform(lambda x: x.quantile(.8))) & (e["at"] < .004)])):
    print(f"{lab:32s} n {len(a):6d}", "| slope of the later gap move on the gap:", " ; ".join(f"{x}->{y} {fm(a, x, y)}" for x in ("d1", "d3", "d5") for y in ("y1", "y2", "y5")))
# the same stocks on other Fridays
p = []
for tt in fr:
    if tt in exd: continue
    ii = np.flatnonzero(np.isfinite(c["g"][tt]) & (c["adv"][tt] > 10)); p.append(pd.DataFrame({"t": tt, **{f"y{h}": (G[tt + h, ii] - G[tt, ii]) / c["sd"][tt, ii] for h in (1, 2, 5)}, **{f"d{k}": (G[tt, ii] - G[tt - k, ii]) / c["sd"][tt, ii] for k in (1, 3, 5)}}))
p = pd.concat(p).replace([np.inf, -np.inf], np.nan).dropna().clip(-5, 99999); print("other Fridays", p.t.nunique(), "|", " ; ".join(f"{x}->{y} {fm(p, x, y)}" for x in ("d1", "d3", "d5") for y in ("y1", "y2", "y5")))
e.to_parquet(O / "pin_events.parquet")
