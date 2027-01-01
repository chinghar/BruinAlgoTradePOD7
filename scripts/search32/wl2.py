"""Bypass check, benchmark of free stocks only. Pressure behind a wall: on exchanges with daily price limits, does the hidden rest of a locked stock's shock reach its network neighbours later? Next-day return of free stocks on (a) share of neighbours locked up minus down, (b) neighbours' visible move, (c) own move. Data to 2012."""
import sys, glob, numpy as np, pandas as pd
k = sys.argv[1]; d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"data/v2/raw/echo/{k}_lim_*.parquet"))]); cur, ex, fx = {"TWN": ("TWD", (260, 245), 31), "KOR": ("KRW", (248, 298), 1100), "THA": ("THB", (110,), 36), "CHN": ("CNY", (249, 250), 7.3)}[k]
d = d[(d.curcdd == cur) & d.exchg.isin(ex)]; d["id"] = d.gvkey + d.iid; d = d.drop_duplicates(["id", "date"]); pv = lambda c: d.pivot(index="date", columns="id", values=c); p, hi, lo, aj, v = (pv(c) for c in ("p", "hi", "lo", "aj", "v")); n = p.notna().sum(axis=1); g = n > n.rolling(60, min_periods=1).median() * .5; p, hi, lo, aj, v = (x[g] for x in (p, hi, lo, aj, v)); D = p.index
x = (p / aj) / (p / aj).shift(1) - 1; frozen = (x == 0).mean(axis=1) > .8; p, hi, lo, aj, v, x = (a[~frozen] for a in (p, hi, lo, aj, v, x)); D = p.index
def lim(t): # limit in force
    if k == "TWN": return .07
    if k == "CHN": return .10
    if k == "THA": return .10 if t < pd.Timestamp("1997-12-01") else .30
    return .06 if t < pd.Timestamp("1996-11-25") else .08 if t < pd.Timestamp("1998-03-02") else .12 if t < pd.Timestamp("1998-12-07") else .15
Lm = pd.Series([lim(t) for t in D], D); up = x.ge(.925 * Lm, axis=0) & (p >= hi * .9995) & x.le(Lm + .012, axis=0); dn = x.le(-.925 * Lm, axis=0) & (p <= lo * 1.0005) & x.ge(-Lm - .012, axis=0); lock = up.astype("float32") - dn.astype("float32"); r = x.where(x.abs().le(Lm + .03, axis=0)); usd = (p * v / fx).rolling(20, min_periods=15).median(); live = (usd > 1e6) & r.notna(); n = live.sum(axis=1)
print(k, "days", len(D), str(D[0])[:10], str(D[-1])[:10], "live stocks", n.groupby(D.year).median().iloc[[0, 5, 10, -1]].astype(int).to_dict(), "| locked up / down % of live stock-days", round(up[live].sum().sum() / live.sum().sum() * 100, 2), round(dn[live].sum().sum() / live.sum().sum() * 100, 2))
nx = {h: r.shift(-h) for h in (1, 2)}; c5 = r.shift(-2).rolling(4).sum().shift(-3); ok = r.where(live); m = ok.mean(axis=1); own = lock.where(live)
print("  locked stock itself, move against the market: next day up-lock", round((nx[1].sub(nx[1].where(live).mean(axis=1), axis=0)[up & live].stack().mean()) * 100, 2), "% down-lock", round((nx[1].sub(nx[1].where(live).mean(axis=1), axis=0)[dn & live].stack().mean()) * 100, 2), "%")
E_ = ok.sub(m, axis=0); H = pd.DataFrame(np.nan, D, p.columns, dtype="float32"); V = H.copy(); mth = pd.Series(D.to_period("M"), D); first = mth[~mth.duplicated()].index; K = 10
for a, t0 in enumerate(first):
    i0 = D.get_loc(t0); i1 = D.get_loc(first[a + 1]) if a + 1 < len(first) else len(D)
    if i0 < 250: continue
    w = E_.iloc[i0 - 250:i0]; c = w.columns[(w.notna().sum() > 180)]; 
    if len(c) < 60: continue
    A = w[c].fillna(0).to_numpy("float32"); A = (A - A.mean(0)) / (A.std(0) + 1e-9); Cn = A.T @ A / len(A); np.fill_diagonal(Cn, -9); j = np.argpartition(-Cn, K, axis=1)[:, :K]; Lk = lock[c].iloc[i0:i1].fillna(0).to_numpy(); Rv = (x[c].iloc[i0:i1]).clip(-.35, .35).fillna(0).to_numpy(); H.iloc[i0:i1, H.columns.get_indexer(c)] = Lk[:, j].mean(2); V.iloc[i0:i1, V.columns.get_indexer(c)] = Rv[:, j].mean(2)
free = live & ~up & ~dn & H.notna(); s0 = r.rolling(60, min_periods=40).std().shift(1)

ref = free & (H.abs() < .05); COST = {"TWN": .0065, "KOR": .0065, "CHN": .0045, "THA": .007}[k]
ex = {h: r.shift(-h).sub(r.shift(-h).where(ref).mean(axis=1), axis=0) for h in (1, 2)}; ex[5] = ex[1].fillna(0) + sum(r.shift(-h).sub(r.shift(-h).where(ref).mean(axis=1), axis=0).fillna(0) for h in (2, 3, 4, 5)); same = r.sub(r.where(ref).mean(axis=1), axis=0); bt = lambda M, y: (lambda z: (z.mean() * 100, (lambda q: q.mean() / q.std() * len(q) ** .5)(z.groupby(level=0).mean()), len(z), z.index.get_level_values(0).nunique()))(y.where(M).stack().dropna())
print(k, "against free stocks without locked neighbours: same-day move | next day | day after | five days")
for a, b_ in ((-1.01, -.45), (-.45, -.25), (-.25, -.05), (.05, .25), (.25, .45), (.45, 1.01)):
    M = free & (H > a) & (H <= b_); q = [bt(M, y) for y in (same, ex[1], ex[2], ex[5])]; print(f"  neighbours locked {a:+.2f} to {b_:+.2f} n {q[1][2]:6d} days {q[1][3]:4d}: " + " | ".join(f"{u[0]:+.2f}% (t {u[1]:+.1f})" for u in q))
hot = H.abs() > .25; sg = np.sign(H)
for nm, M in (("own move with the neighbours, above 2%", hot & (same * sg > .02)), ("own move small", hot & ((same * sg).abs() <= .02)), ("own move against the neighbours", hot & (same * sg < -.02))):
    q = bt(free & M, ex[1] * sg); print(f"  hot, {nm:40s}: next day in the neighbours' direction {q[0]:+.2f}% (t {q[1]:+.1f}, n {q[2]}, days {q[3]})")
for th in (.25, .45):
    w = (-sg).where(free & (H.abs() > th), 0); g = (w * ex[1].clip(-.3, .3)).sum(axis=1) / w.abs().sum(axis=1).clip(lower=5); c = COST * w.abs().sum(axis=1) / w.abs().sum(axis=1).clip(lower=5); z, zn = g, g - c; s = lambda a: a.mean() / a.std() * 245 ** .5; print(f"  book against the neighbours, share locked above {th}: gross Sharpe {s(z):+.2f} net {s(zn):+.2f} gain a trade {(w * ex[1]).sum().sum() / w.abs().sum().sum() * 100:+.2f}% cost {COST * 100:.2f}% | gross by period", z.groupby(pd.cut(z.index.year, [1995, 2000, 2004, 2008, 2012])).apply(s).round(1).tolist())
