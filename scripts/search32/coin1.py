"""Coins 2020-2022 only, 8-hour bars: which states predict the next day, 3 days, week? Perpetual against spot as two coupled bodies. Trade 8 hours after the signal."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path("data/v2/raw/perp"); rd = lambda k: pd.concat([pd.read_parquet(R / f"{k}_{y}.parquet") for y in (2020, 2021, 2022)]); pairs = pd.read_parquet(R / "pairs.parquet").set_index("perp"); B = 28800000
pv = lambda d, c: d.assign(b=(d.t // B)).groupby(["b", "sym"])[c].last().unstack(); p, s, f = rd("perp"), rd("spot"), rd("fund"); P, VP = pv(p, "close"), pv(p, "qv"); f["b"] = ((f.t + 60000) // B); F = f.groupby(["b", "sym"]).rate.sum().unstack()
ok_ = [c for c in P if c in pairs.index]; P, VP = P[ok_], VP[ok_]; sp = pairs.loc[ok_, "spot"]; X = pv(s, "close").reindex(columns=sp.values); V = pv(s, "qv").reindex(columns=sp.values); X.columns = V.columns = ok_; X = X.mul(pairs.loc[ok_, "k"].values, axis=1); ix = range(P.index.min(), P.index.max() + 1); P, VP, X, V = (a.reindex(ix) for a in (P, VP, X, V)); F = F.reindex(index=ix, columns=ok_).fillna(0).shift(-1)   # funding stamped at the end of bar b
# price bars are stamped with open time: P.loc[b] is known at (b+1)*8h; the funding paid at that moment is F.loc[b] after the shift
st = {"USDC", "BUSD", "TUSD", "DAI", "FDUSD", "USDP"}; r = np.log(P).diff(); rs = np.log(X).diff(); liq = VP.rolling(90, min_periods=60).median() * 3; U = (liq > 1e7) & P.notna() & X.notna() & (P.notna().rolling(180).sum() > 170); U = U & ~pd.DataFrame({c: c[:-4] in st for c in ok_}, index=P.index)
U &= (U.sum(axis=1) >= 20).values[:, None]; print("coins per bar", U.sum(axis=1)[U.any(axis=1)].describe().round(0).to_dict()); sd = r.rolling(180, min_periods=90).std()
hold = lambda h: (r - F).rolling(h).sum().shift(-h - 1)                                                          # profit of a long perpetual after funding, entered one bar after the signal
base = lambda a, n: a.rolling(n).sum(); ab = lambda a, k, n=90: np.log(base(a, k) / k) - np.log(a.rolling(n, min_periods=60).median().shift(k)); dmd = lambda a: a.sub(a.where(U).mean(axis=1), axis=0); rx = dmd(r); z = lambda k: base(rx, k) / (sd * k ** .5); g = np.log(P / X)
sh = np.log(VP / V.where(V > 0)); S_ = {}
for k in (1, 3, 9, 21, 63): S_[f"move {k}"] = z(k)
for k in (3, 21): S_[f"funding {k}"] = base(F, k); S_[f"gap perp-spot {k}"] = g.rolling(k).mean(); S_[f"abnormal volume {k}"] = ab(VP + V, k); S_[f"abnormal perp share {k}"] = ab(VP, k) - ab(V, k); S_[f"perp share level {k}"] = sh.rolling(k).mean()
S_["funding change"] = base(F, 9) - base(F, 9).shift(21); S_["volatility"] = sd; S_["volume level"] = np.log(liq); S_["vol ratio"] = r.rolling(21).std() / sd
for k in (3, 9, 21):
    a = (ab(VP, k) - ab(V, k)); a = a.sub(a.where(U).mean(axis=1), axis=0).clip(-1.5, 1.5); S_[f"move x perp share {k}"] = z(k) * a; b = ab(VP + V, k); S_[f"move x volume {k}"] = z(k) * b.sub(b.where(U).mean(axis=1), axis=0).clip(-2, 2); dg = g.rolling(3).mean() - g.rolling(3).mean().shift(k); S_[f"gap opened {k}"] = dg
S_["same clock hour, 1-5 days ago"] = sum(rx.shift(3 * k - 1 + 0) for k in range(1, 6)) / sd; S_["other hours, 1-5 days ago"] = (base(rx, 15) - sum(rx.shift(3 * k - 1) for k in range(1, 6))) / sd; S_["same hour of week, 1-4 weeks"] = sum(rx.shift(21 * k - 1) for k in range(1, 5)) / sd
vw = (P * (VP + V)).rolling(63).sum() / (VP + V).rolling(63).sum(); S_["price over centre of mass 21d"] = np.log(P / vw) / (sd * 63 ** .5); S_["centre of mass over centre of time 21d"] = np.log(vw / P.rolling(63).mean()) / (sd * 63 ** .5); vt = (P * (VP + V)).rolling(21).sum() / (VP + V).rolling(21).sum(); S_["centre of mass over centre of time 7d"] = np.log(vt / P.rolling(21).mean()) / (sd * 21 ** .5)
cv = rs.rolling(90).corr(g.diff()); S_["gap follows price (beta)"] = cv
out = []; yr = pd.to_datetime((P.index.values + 1) * B, unit="ms").year
for n, a in S_.items():
    k_ = a.where(U).rank(axis=1, pct=True) - .5; w = k_.div(k_.abs().sum(axis=1), axis=0) * 2; row = [n]
    for h in (1, 3, 9, 21):
        y = hold(h); y = y.sub(y.where(U).mean(axis=1), axis=0); ic = (k_ * (y.where(U).rank(axis=1, pct=True) - .5)).mean(axis=1) * 12; pnl = (w * y).sum(axis=1, min_count=10); pnl = pnl[pnl.notna()]; q = pnl.iloc[::h]; row += [pnl.mean() / h * 3 * 1e4, q.mean() / q.std() * len(q) ** .5]
    row += [w.diff().abs().sum(axis=1).mean() * 3]; out.append(row)
pd.set_option("display.width", 250); print("long top, short bottom by rank, gross exposure 2: bp per day (t), by holding time in 8-hour bars; last column: turnover per day at full rebalancing")
print(pd.DataFrame(out, columns=["state", "8h", "t", "1d", "t", "3d", "t", "7d", "t", "turn"]).round(1).to_string(index=False))
