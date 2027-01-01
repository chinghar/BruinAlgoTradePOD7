"""Top-heavy or bottom-heavy over longer windows: centre of mass (volume) against centre of count (trades) and centre of time, over W days. 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path("data/v2/raw"); S = Path(__file__).parent; pd.set_option("display.width", 230)
C = ["date", "permno", "cprc", "csize", "oprc", "osize", "vw_price_m", "avg_price_m", "total_dollar_m", "total_vol_m", "total_n_trades_m"]
d = pd.concat([pd.read_parquet(R / f"micro/{y}.parquet", columns=C) for y in range(2004, 2013)], ignore_index=True); c = pd.concat([pd.read_parquet(R / f"crsp_{y}.parquet", columns=["permno", "date", "ret", "shrout", "prc"]) for y in range(2004, 2013)]); d = d.merge(c, on=["permno", "date"]).sort_values(["permno", "date"]).reset_index(drop=True)
days = np.sort(d.date.unique()); P = lambda x: pd.DataFrame({"t": np.searchsorted(days, d.date.values), "p": d.permno.values, "x": x}).pivot(index="t", columns="p", values="x").astype("float64")
v = d.total_vol_m.astype("float64") - d.csize.fillna(0) - d.osize.fillna(0); dol = d.total_dollar_m.astype("float64") - d.csize.fillna(0).astype("float64") * d.cprc - d.osize.fillna(0).astype("float64") * d.oprc; n = (d.total_n_trades_m - 2).clip(lower=1); vw = dol / v.where(v > 0); av = (d.avg_price_m.astype("float64") * d.total_n_trades_m - d.cprc - d.oprc) / n
lr = np.log1p(P(d.ret.clip(-.9, 3))); lp = lr.fillna(0).cumsum().where(lr.notna()); px = P(d.cprc); adj = np.exp(lp) / px            # total-return price per raw price: puts every day on one scale
VW, AV, N, SH, TO = P(vw) * adj, P(av) * adj, P(n), P(v), P(dol); SHa = TO / VW; rel = lambda a: a                              # shares on the adjusted scale
ok = (px >= 5) & lr.notna() & (TO.rolling(20, min_periods=10).mean() > 2e7); mk = lr.where(ok).mean(axis=1); cum = lr.sub(mk, axis=0).fillna(0).cumsum(); F = {h: (cum.shift(-h) - cum) * 1e4 for h in (1, 5, 20)}; F["6-20"] = (cum.shift(-20) - cum.shift(-5)) * 1e4
roll = lambda x, W: x.rolling(W, min_periods=int(W * .7)).sum(); ctl = {"r1": lr, "r5": lp - lp.shift(5), "r20": lp - lp.shift(20), "r60": lp - lp.shift(60), "r250": lp - lp.shift(250), "turn": np.log(TO.rolling(20).mean()), "sz": np.log(P(d.prc.abs() * d.shrout))}
rk = lambda x: x.where(ok).rank(axis=1, pct=True) - .5; CT = {k: rk(x).fillna(0).values for k, x in ctl.items()}; T0 = 260
def fm(x, step=1):
    X0 = rk(x).values; res = {}
    for h, y in F.items():
        b = []; H = 20 if h == "6-20" else h
        for t in range(T0, len(days) - 20, 1):
            u = np.isfinite(X0[t]) & np.isfinite(y.values[t]) & ok.values[t]
            if u.sum() < 200: continue
            A = np.column_stack([X0[t, u]] + [c_[t, u] for c_ in CT.values()] + [np.ones(u.sum())]); b.append(np.linalg.lstsq(A, np.clip(y.values[t, u], -2500, 2500), rcond=None)[0][0])
        b = np.array(b); g = b - b.mean(); s2 = (g @ g) / len(b) + 2 * sum((1 - k / (H + 1)) * (g[k:] @ g[:-k]) / len(b) for k in range(1, H + 1)); res[f"+{h}"] = f"{b.mean():6.1f} ({b.mean() / (s2 / len(b)) ** .5:4.1f})"
    return res
out = {}
for W in (1, 3, 5, 10, 20, 60):
    vwW = roll(VW * SHa, W) / roll(SHa, W); avW = roll(AV * N, W) / roll(N, W); ti = roll(AV, W) / AV.notna().rolling(W).sum(); DW = np.log(avW / vwW); within = roll(np.log(AV / VW), W)
    out[f"W={W}: count against volume"] = fm(DW); out[f"W={W}: sum of daily dipoles"] = fm(within)
    if W > 1: out[f"W={W}: time against count"] = fm(np.log(ti / avW))
    print(W, end=" ", flush=True)
print("\nbp from lowest to highest rank, past returns, turnover and size held fixed (t, overlap-corrected)"); print(pd.DataFrame(out).T.to_string())
