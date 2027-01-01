"""Fibre bundle of short sellers, 2013-2017. (1) Mechanism: does a holder cut short i after its OTHER shorts moved against it? (2) Price: do stocks whose holders are losing elsewhere rise next? Positions count from the day after they were reported; entry one close later."""
import numpy as np, pandas as pd, re
O = "data/v2/raw/eushort/"; e = pd.read_parquet(O + "reg.parquet"); p = pd.read_parquet(O + "px.parquet"); CUT = {"LLP", "LP", "LTD", "LIMITED", "INC", "LLC", "PLC", "AG", "SA", "CAPITAL", "MANAGEMENT", "ASSET", "PARTNERS", "UK", "EUROPE", "INTERNATIONAL", "ADVISORS", "ADVISERS", "THE"}
e["h"] = e.h.fillna("").str.upper().map(lambda x: " ".join([w for w in re.sub(r"[^A-Z0-9 ]", " ", x).split() if w not in CUT][:2])); e["d"] = pd.to_datetime(e.d); e["rd"] = pd.to_datetime(e.rd, errors="coerce"); e["k"] = e[["rd"]].max(axis=1).where(e.rd.notna() & (e.rd >= e.d) & (e.rd <= e.d + pd.Timedelta(days=10)), e.d + pd.Timedelta(days=1)); e["s"] = pd.to_numeric(e.s, errors="coerce"); e = e.dropna(subset=["isin", "s", "k"]); e = e[(e.s >= 0) & (e.s < 20)].sort_values(["k", "d"])
p = p.sort_values("v").drop_duplicates(["isin", "date"], keep="last"); cur = p.groupby("isin").curcdd.agg(lambda x: x.mode()[0]); pv = lambda c: p.pivot(index="date", columns="isin", values=c); P, AJ, TR, VO, SH = (pv(c) for c in ("p", "aj", "tr", "v", "sho")); bd = P.notna().sum(axis=1) > 500; P, AJ, TR, VO, SH = (x[bd] for x in (P, AJ, TR, VO, SH)); D, I = P.index, P.columns; TR = TR.ffill().fillna(1); fx = cur.map({"EUR": 1, "GBP": 1.25, "SEK": .106, "DKK": .134, "PLN": .235, "HUF": .0032, "CHF": .9}).reindex(I).fillna(1)
r = np.log(P / AJ * TR).diff().clip(-.4, .4); SH = SH.ffill().bfill(); mc = (P * SH * fx); adv = (P * VO * fx).rolling(60, min_periods=30).median(); grp = cur.reindex(I); ma = pd.concat([r[g].sub(r[g].mean(axis=1), axis=0) for g in (list(grp[grp == "EUR"].index), list(grp[grp == "GBP"].index), list(grp[~grp.isin(["EUR", "GBP"])].index))], axis=1)[I]
print("median price by currency", P.median().groupby(grp).median().round(1).head(4).to_dict(), "| cap known", round(mc.notna().mean().mean(), 2), "median cap m EUR", round(mc.median().median() / 1e6), "median daily value m EUR", round(adv.median().median() / 1e6, 2), "days", len(D))
H = pd.Index(sorted(e.h.unique())); hi, ii = {h: n for n, h in enumerate(H)}, {i: n for n, i in enumerate(I)}; e = e[e["isin"].isin(ii)]; ev = [(int(D.searchsorted(k, side="left")), hi[h], ii[i], s, d) for k, h, i, s, d in zip(e.k, e.h, e["isin"], e.s, e.d)]; A = np.zeros((len(H), len(I))); last = np.full(A.shape, -9999); R5 = ma.rolling(5).sum().shift(0).fillna(0).to_numpy(); M1, AD, V = mc.ffill(limit=5).fillna(0).to_numpy(), adv.to_numpy(), ma.rolling(60, min_periods=30).std().to_numpy(); q = 0; PI = np.full(P.shape, np.nan); TS, CO, NM = PI.copy(), PI.copy(), np.zeros(len(D)); pairs = []; hist = {}
ev.sort(key=lambda x: x[0])
for t in range(len(D)):
    while q < len(ev) and ev[q][0] <= t: _, h, i, s, _ = ev[q]; A[h, i] = s if s >= .5 else 0; last[h, i] = t; q += 1
    A[(t - last > 260)] = 0; X = A * M1[t] / 100; B = X.sum(1); act = (A > 0).sum(1) >= 3; hist[t] = A.copy() if t % 5 == 0 else None
    if t < 130: continue
    G = X @ R5[t]; h_, i_ = np.nonzero(A * act[:, None]); x = X[h_, i_]; oth = (G[h_] - x * R5[t, i_]) / np.maximum(B[h_] - x, 1); okk = (B[h_] - x) > .2 * B[h_]; h_, i_, oth, x = h_[okk], i_[okk], oth[okk], x[okk]; oth = oth - np.average(oth, weights=np.maximum(x, 1)); pi, ts = np.zeros(len(I)), A.sum(0); np.add.at(pi, i_, A[h_, i_] * oth); has = np.zeros(len(I), bool); has[i_] = True; PI[t, has] = pi[has]; TS[t] = ts; NM[t] = has.sum()
    if t % 5 == 0: pairs.append(np.c_[np.full(len(h_), t), h_, i_, oth, R5[t, i_], A[h_, i_]])
print("holders with 3 or more names a day", round(np.mean([(hist[t] > 0).sum(1).__ge__(3).sum() for t in hist if hist[t] is not None and t > 130])), "| stocks with a signal a day", round(NM[130:].mean()))
Q = np.concatenate(pairs); Q = Q[Q[:, 0] < max(t for t in hist if hist[t] is not None) - 20]; t_, h_, i_ = Q[:, :3].astype(int).T; 
for k in (5, 10, 20):
    dS = np.array([hist[a + k][b, c] for a, b, c in zip(t_, h_, i_)]) - Q[:, 5]; gone = (dS + Q[:, 5] == 0); Y = dS; F = np.c_[np.ones(len(Q)), Q[:, 3], Q[:, 4], Q[:, 5]]; o = []
    for a in np.unique(t_ // k): m = t_ // k == a; o.append(np.linalg.lstsq(F[m], Y[m], rcond=None)[0] if m.sum() > 50 else np.full(4, np.nan))
    o = np.array(o); o = o[np.isfinite(o[:, 0])]; b = o.mean(0); tt = b / o.std(0) * len(o) ** .5; print(f"(1) change of the position in % of shares over {k} days: other shorts up 10% -> {b[1] * .1:+.4f} (t {tt[1]:+.1f}); this stock up 10% -> {b[2] * .1:+.4f} (t {tt[2]:+.1f}); mean size {Q[:, 5].mean():.2f}, n {len(Q)}")
np.savez_compressed(O + "pi.npz", PI=PI, TS=TS); ok = (AD > 1e6) & np.isfinite(PI) & np.isfinite(V); dtc = M1 / 100 / np.maximum(AD, 1); fwd = {n: ma.shift(-1 - a).rolling(b - a).sum().shift(-(b - a - 1)).to_numpy() for n, (a, b) in {"days 2-6": (1, 6), "days 7-21": (6, 21), "days 22-61": (21, 61)}.items()}
def fm(Y, cols, st):
    o = []
    for t in range(135, len(D) - 65, st):
        m = ok[t] & np.isfinite(Y[t]); 
        if m.sum() < 60: continue
        Fz = [np.ones(m.sum())] + [(lambda z: (z - z.mean()) / (z.std() + 1e-12))(pd.Series(c[t][m]).rank().pipe(lambda u: u.fillna(u.mean())).fillna(0).to_numpy()) for c in cols]; o.append(np.linalg.lstsq(np.column_stack(Fz), Y[t][m], rcond=None)[0][1:])
    o = np.array(o); return o.mean(0) * 1e4, o.mean(0) / o.std(0) * len(o) ** .5, len(o)
r21 = ma.rolling(21).sum().to_numpy(); r250 = ma.rolling(250, min_periods=120).sum().to_numpy()
for n, Y in fwd.items():
    b, tt, k = fm(Y, [PI * dtc, PI, R5, r21, r250, TS], {"days 2-6": 5, "days 7-21": 15, "days 22-61": 40}[n]); print(f"(2) {n}: bp per sd, losing elsewhere x days to cover {b[0]:+.1f} (t {tt[0]:+.1f}) | losing elsewhere {b[1]:+.1f} (t {tt[1]:+.1f}) | own week {b[2]:+.1f} (t {tt[2]:+.1f}) | own month {b[3]:+.1f} (t {tt[3]:+.1f}) | total short {b[5]:+.1f} (t {tt[5]:+.1f}) | dates {k}")
s = lambda a: a.mean() / a.std() * 252 ** .5
for nm, x in (("losing elsewhere", PI), ("x days to cover", PI * dtc)):
    for h in (5, 20):
        w = pd.DataFrame(np.where(ok, x, np.nan), D, I).rank(axis=1, pct=True) - .5; w = (w / V).sub((w / V).mean(axis=1), axis=0).fillna(0); w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0).rolling(h, min_periods=1).mean().shift(1); g = (w.shift(1) * r).sum(axis=1).iloc[140:]; c = w.diff().abs().sum(axis=1).shift(1).iloc[140:] * 1e-3; print(f"(3) book {nm}, hold {h}: gross {s(g):+.2f} net of 10 bp {s(g - c):+.2f} by year", g.groupby(g.index.year).apply(s).round(1).to_dict())
