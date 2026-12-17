"""E10 (I2 + E1): dual-class share pairs. Spread = cumulative log total-return difference of two classes of one
permco. z from a rolling 250-day window (mean, sd of spread levels). Enter |z| > entry (short rich, long cheap),
exit when |z| < exit or after max_hold days. Signal at close t, trade at close t+1. Costs per leg traded, borrow 1%/yr
on the short leg. Daily book: equal capital per open pair ($1 per leg). 1997-2024."""
import itertools
import numpy as np, pandas as pd
from netspec.edge import data, bt, wrev

cols = ["permno", "permco", "date", "ret", "prc", "vol", "shrcd"]
frames = []
for y in range(1997, 2025):
    d = data.crsp_daily(y, y, cols=cols)
    d = d[d["shrcd"].isin([10, 11])]
    n = d.groupby("permco")["permno"].nunique()
    frames.append(d[d["permco"].isin(n[n >= 2].index)])
d = pd.concat(frames)
d["dv"] = d["prc"].abs() * d["vol"]
R = d.pivot_table(index="date", columns="permno", values="ret")
DV = d.pivot_table(index="date", columns="permno", values="dv")
pc = d.groupby("permno")["permco"].first()
# pairs: the two permnos of a permco with the most common trading days (>= 500)
pairs = []
for co, g in pc.groupby(pc):
    ps = [x for x in g.index if x in R.columns]
    best = None if len(ps) < 2 else max(itertools.combinations(ps, 2), key=lambda ab: (R[list(ab)].notna().all(1)).sum())
    if best and (R[list(best)].notna().all(1)).sum() >= 500:
        pairs.append(best)
print("pairs", len(pairs))
lr = np.log1p(R)


def run_pair(a, b, entry, exit_, maxh, win=250, minliq=0.0):
    x = (lr[a] - lr[b]).where(R[a].notna() & R[b].notna())
    s = x.fillna(0).cumsum().where(x.notna())
    mu = s.rolling(win, min_periods=win).mean()
    sd = s.rolling(win, min_periods=win).std()
    liq = pd.concat([DV[a], DV[b]], axis=1).rolling(60, min_periods=40).mean().min(axis=1).reindex(s.index)
    z = ((s - mu) / sd).where(liq >= minliq).values
    pos = np.zeros(len(s))  # position held over day t+1 decided at close t: +1 = long a, short b
    cur, held = 0.0, 0
    for i in range(len(s)):
        zi = z[i]
        if np.isnan(zi):
            cur, held = 0.0, 0
        elif cur == 0 and abs(zi) > entry:
            cur, held = -np.sign(zi), 0
        elif cur != 0:
            held += 1
            if abs(zi) < exit_ or held >= maxh or np.sign(zi) == np.sign(cur):
                cur, held = 0.0, 0
        pos[i] = cur
    pos = pd.Series(pos, index=s.index).shift(1).fillna(0)  # skip a day: act at close t+1
    return pos


res = []
facs = None
fd = data.kf("F-F_Research_Data_Factors_daily").join(data.kf("F-F_Research_Data_5_Factors_2x3_daily")[["RMW", "CMA"]]).join(data.kf("F-F_Momentum_Factor_daily"))
fd.columns = [c.strip() for c in fd.columns]
for entry, exit_, maxh, minliq in itertools.product([1.5, 2.0, 2.5], [0.5], [60], [1e6, 5e6]):
    P, G = [], []
    ntr = 0
    for a, b in pairs:
        pos = run_pair(a, b, entry, exit_, maxh, minliq=minliq)
        ra, rb = R[a].fillna(0), R[b].fillna(0)
        g = pos.shift(1).fillna(0) * (ra - rb)           # held over day t: pos decided at t-1
        to = pos.diff().abs().fillna(0) * 2               # both legs
        ntr += int((pos.diff().fillna(0) != 0).sum() / 2)
        P.append(pd.DataFrame({"g": g, "to": to, "open": pos.shift(1).fillna(0).abs()}))
    gsum = sum(p["g"] for p in P); tsum = sum(p["to"] for p in P); osum = sum(p["open"] for p in P)
    for bps in [10, 25]:
        net_pnl = gsum - tsum * bps / 1e4 - osum * 0.01 / 252
        r_g = (gsum / osum.replace(0, np.nan)).fillna(0)
        r = (net_pnl / osum.replace(0, np.nan)).fillna(0)
        r = r[r.index >= "1998-01-01"]
        a_, t_, _ = bt.alpha(r, fd.reindex(r.index)[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]], 10)
        rec = r[r.index > r.index.max() - pd.DateOffset(years=5)]
        res.append(dict(minliq=minliq, entry=entry, exit=exit_, maxh=maxh, bps=bps, trades=ntr, avg_open=float(osum.mean()),
                        sr_g=bt.sharpe(r_g[r_g.index >= "1998"], 252), sr=bt.sharpe(r, 252), ann=r.mean() * 252,
                        alpha_ann=a_ * 252, alpha_t=t_, ret5=float(rec.sum()),
                        pnl_per_trade_bps=float((gsum.sum() - tsum.sum() * bps / 1e4) / max(ntr, 1) * 1e4)))
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
bt.log({"id": "E10b", "family": "I2/E1 dual-class pairs", "desc": "E10 restricted to pairs whose both classes have 60d mean $vol >= $1M/$5M (known at t); cumulative log total-return spread of two classes per permco (pairs with >=500 common days), 250d z-score, entry 1.5/2/2.5, exit 0/0.5, max hold 20/60d, skip-1-day execution, 10/25bps per leg + 1%/yr borrow; equal capital per open pair; alpha FF5+Mom daily NW10; 1998-2024",
        "n_pairs": len(pairs), "n_configs": len(df), "results": df.round(4).to_dict("records")})
