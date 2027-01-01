"""Gauss's law on the closing auction: does the net push summed over all stocks tell where the market goes next? 2004-2012."""
import numpy as np, pandas as pd, statsmodels.api as sm, glob
q = pd.concat([pd.read_parquet(f"data/v2/raw/kick/iid_{y}.parquet", columns=["date", "permno", "cb", "ca", "cprc", "csize", "dv", "buy", "sell"]) for y in range(2004, 2013)]).drop_duplicates(["date", "permno"])
c = pd.concat([pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "prc", "shrout", "ret"]) for y in range(2004, 2013)]); q = q.merge(c, on=["date", "permno"]); q["me"] = q.prc.abs() * q.shrout
q["k"] = (q.prc.abs() / ((q.cb + q.ca) / 2) - 1).clip(-.01, .01); q = q[(q.prc.abs() > 5)]; q["rk"] = q.groupby("date").me.rank(ascending=False); q = q[q.rk <= 500]
g = q.groupby("date"); w = g.apply(lambda d: pd.Series(dict(net=np.average(d.k, weights=d.me) * 1e4, eq=d.k.mean() * 1e4, temp=(d.k ** 2).mean() ** .5 * 1e4, share=(np.sign(d.k)).mean(), oib=(d.buy.sum() - d.sell.sum()) / d.dv.sum(), auc=(d.csize * d.cprc).sum() / d.dv.sum(), mkt=np.average(d.ret.fillna(0), weights=d.me))))
e = pd.read_parquet("data/v2/raw/etf/dsf_1998_2012.parquet"); s = e[e.permno == 84398].set_index("date"); s = s if len(s) else None
spy = s.ret if s is not None else w.mkt; w["spy"] = spy; w = w.dropna(subset=["spy"]); print(w.describe().round(3).to_string())
w["temp_rel"] = np.log(w.temp.rolling(5).mean() / w.temp.rolling(250, min_periods=120).median()); w["net5"] = w.net.rolling(5).sum(); w["auc_rel"] = np.log(w.auc.rolling(5).mean() / w.auc.rolling(120, min_periods=60).mean()); vol = w.spy.rolling(20).std()
for h in (1, 5, 21):
    y = w.spy[::-1].rolling(h).sum()[::-1].shift(-1) * 1e4; out = []
    for n in ("net", "eq", "share", "net5", "oib", "temp_rel", "auc_rel"):
        d = pd.concat([y, w[n], w.spy, vol], axis=1).dropna(); d.columns = ["y", "x", "r", "v"]; d["x"] = (d.x - d.x.mean()) / d.x.std(); m = sm.OLS(d.y, sm.add_constant(d[["x", "r", "v"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 2 * h}); out.append(f"{n} {m.params.x:.1f} ({m.tvalues.x:.1f})")
    print("next", h, "days, bp per sd (t):", " | ".join(out))
