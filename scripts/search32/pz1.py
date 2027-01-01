"""Three laws tied to clocks. (a) Every country has its own phase in the month: learn relative returns by business day on 1988-2006, trade them on futures 2007-2012. (b) Speed of the roll into the next contract (Avrami growth): does an early or late roll push price? (c) Bond futures around month end and on auction weekdays."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import R, M, d
from lx5 import C, N
from lx6 import strip
s = lambda a: a.mean() / a.std() * 252 ** .5
def clock(i): one = pd.Series(1, i); p = i.to_period("M"); f = one.groupby(p).cumsum(); b = one[::-1].groupby(p[::-1]).cumsum()[::-1]; return pd.Series(np.where(b <= 11, -b, f), i)
k = clock(C.index); X = C.sub(C.mean(axis=1), axis=0); F = X.copy(); Rn = R[N]; F["2007":] = Rn.sub(Rn.mean(axis=1), axis=0)["2007":].reindex(F["2007":].index); sd = X.rolling(250, min_periods=120).std().shift(1)
print("(a) national phases, relative, walk-forward from 1995")
for w in (1, 3):
    W = pd.DataFrame(0., F.index, N)
    for y in range(1995, 2013): h = (F / sd)[:str(y - 1)]; pr = h.groupby(k[h.index]).mean(); cnt = h.groupby(k[h.index]).count(); z = pr * cnt ** .5; z = z.reindex(sorted(z.index)).rolling(w, center=True, min_periods=1).mean(); t = F.loc[str(y)].index; W.loc[t] = z.reindex(k[t]).to_numpy()
    W = W.sub(W.mean(axis=1), axis=0).clip(-3, 3); g = (W * F / sd).sum(axis=1) / 8; c = (W.diff().abs() * 2e-4 / sd).sum(axis=1) / 8; n = (g - c)["1995":]; print(f"  smoothing {w} days: gross {s(g['1995':]):+.2f} net {s(n):+.2f} [95-00 {s(n['1995':'2000']):+.2f}, 01-06 {s(n['2001':'2006']):+.2f}, futures 07-12 {s(n['2007':'2012']):+.2f}]")
print("(b) speed of the roll: excess share already in the next contract 3-10 days before expiry, against return of the next 5 days")
B = {762474: "BUND", 762475: "BOBL", 762476: "SCHATZ"}; rows = []
for i, nm in (M | B).items():
    x = d[d.id == i]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].copy(); x["k"] = x.groupby("date").expiration.rank(method="dense"); v = x.pivot_table(index="date", columns="k", values="vol").fillna(0); near = x[x.k == 1].drop_duplicates("date").set_index("date").ttm; sh = (v[2] / (v[1] + v[2]).replace(0, np.nan)); r = R[nm] if nm in R else strip(i)[0][1]
    spread = x[x.k <= 2].sort_values(["fut", "date"]); spread["r"] = spread.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))); q = spread.pivot_table(index="date", columns="k", values="r"); cal = (q[1] - q[2])
    z = pd.DataFrame({"sh": sh, "ttm": near, "f5": r.rolling(5).sum().shift(-6) / r.rolling(120, min_periods=60).std() / 5 ** .5, "c5": cal.rolling(5).sum().shift(-5), "m5": r.rolling(5).sum() / r.std() / 5 ** .5}).dropna(subset=["sh"]); z = z[z.ttm.between(3, 10)]; z["ex"] = z.sh - z.groupby("ttm").sh.transform(lambda a: a.expanding().mean().shift(1)); z["name"] = nm; rows.append(z.reset_index())
z = pd.concat(rows); z["grp"] = z.name.isin(B.values()); 
for g, a in z.dropna(subset=["ex", "f5"]).groupby("grp"): e = a.groupby(["name", pd.Grouper(key="date", freq="ME")])[["ex", "f5", "c5", "m5"]].mean().dropna(); c = e.corr(); print("  bonds " if g else "  shares", "rolls", len(e), "corr(early roll, next return)", round(c.loc["ex", "f5"], 3), "t", round(c.loc["ex", "f5"] * len(e) ** .5, 1), "| with past return", round(c.loc["ex", "m5"], 3), "| calendar spread", round(c.loc["ex", "c5"], 3))
print("(c) bonds 2007-2012"); b = pd.DataFrame({n: strip(i)[0][1] for i, n in B.items()})["2007-02":]; kb = clock(b.index); zb = (b / b.rolling(120, min_periods=40).std().shift(1)).mean(axis=1); m = zb.groupby(kb).agg(["mean", "sem"]); print("  by business day from month end (t):", {int(j): round(a / e, 1) for j, (a, e) in m.iterrows() if abs(j) <= 8}); print("  by weekday, Sharpe:", {w: round(s(zb[zb.index.weekday == w]) / 5 ** .5, 2) for w in range(5)})
for nm, w in {"long last 3 days": kb.isin([-3, -2, -1]), "long last 5, short days 4-8": kb.isin([-5, -4, -3, -2, -1]).astype(int) - kb.isin([4, 5, 6, 7, 8]).astype(int)}.items(): g = zb * w.astype(float); print("  ", nm, round(s(g), 2), "halves", round(s(g[:"2009"]), 2), round(s(g["2010":]), 2))
