"""Does the push on the whole market in the closing auction come back overnight? SPY, 2004-2012."""
import numpy as np, pandas as pd, statsmodels.api as sm
C = ["date", "permno", "ob", "oa", "mb", "ma", "cb", "ca", "cprc", "csize", "dv"]; L = []
for y in range(2004, 2013):
    d = pd.read_parquet(f"data/v2/raw/kick/iid_{y}.parquet"); c = pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "prc", "shrout"]); d = d.merge(c, on=["date", "permno"]); d["me"] = d.prc.abs() * d.shrout; d["rk"] = d.groupby("date").me.rank(ascending=False); d = d[d.rk <= 500]
    d["k"] = (d.prc.abs() / ((d.cb + d.ca) / 2) - 1).clip(-.01, .01) * 1e4; d["on"] = np.nan; L.append(d[["date", "permno", "me", "k", "ob", "oa", "cb", "ca", "prc"]])
d = pd.concat(L); d["m"] = (d.cb + d.ca) / 2; d["o"] = (d.ob + d.oa) / 2; days = np.sort(d.date.unique()); nx = dict(zip(days[:-1], days[1:])); a = d[["date", "permno", "o", "m", "prc"]].rename(columns={"o": "o1", "m": "m1", "prc": "p1"}); d["nd"] = d.date.map(nx); d = d.merge(a.rename(columns={"date": "nd"}), on=["nd", "permno"])
d["night"] = (d.o1 / d.m - 1).clip(-.1, .1) * 1e4; d["day"] = (d.m1 / d.o1 - 1).clip(-.1, .1) * 1e4; d["today"] = (d.m / d.o - 1).clip(-.1, .1) * 1e4; w = lambda c: (d[c] * d.me).groupby(d.date).sum() / d.me.where(d[c].notna()).groupby(d.date).sum(); z = pd.DataFrame({c: w(c) for c in ("k", "night", "day", "today")}); z["ab"] = z.k.abs()
print(z.describe().round(1).to_string()); z = z[(z.k.abs() < 30)]
for y in ("night", "day"):
    for s, e in (("2004", "2012"), ("2004", "2007"), ("2008", "2012")):
        q = z.loc[s:e]; x = sm.add_constant(pd.DataFrame({"kick": q.k / q.k.std(), "today": q.today / q.today.std()})); m = sm.OLS(q[y], x).fit(cov_type="HAC", cov_kwds={"maxlags": 5}); print(y, s, e, m.params.round(1).to_dict(), m.tvalues.round(1).to_dict())
p = -np.sign(z.k) * (z.k.abs() > z.k.abs().rolling(250, min_periods=60).median().shift(1)) * z.night; print("trade against big market kicks overnight: mean bp", round(p.mean(), 2), "Sharpe", round(p.mean() / p.std() * 252 ** .5, 2))
