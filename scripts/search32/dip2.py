"""Anatomy of the dipole: shape by decile, periods, size, and its parts (where do big buyers, big sellers, small buyers and small sellers trade inside the day's range?)."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path("data/v2/raw"); S = Path(__file__).parent; d = pd.read_parquet(S / "dip.parquet"); pd.set_option("display.width", 230)
e = pd.concat([pd.read_parquet(R / f"micro/{y}.parquet", columns=["date", "permno", "exchcd", "avg_buy_price_inst50k", "avg_sell_price_inst50k", "avg_buy_price_retail", "avg_sell_price_retail", "buy_dv_inst50k", "sell_dv_inst50k", "vwavg_buy_price_lr", "vwavg_sell_price_lr"]).astype({"avg_buy_price_retail": "float32", "avg_sell_price_retail": "float32", "avg_buy_price_inst50k": "float32", "avg_sell_price_inst50k": "float32"}) for y in range(2005, 2013)]); d = d.merge(e, on=["date", "permno"])
L = lambda a: np.log(d[a] / d.av).clip(-.03, .03); d["big buyers"] = L("avg_buy_price_inst50k"); d["big sellers"] = L("avg_sell_price_inst50k"); d["retail buyers"] = L("avg_buy_price_retail"); d["retail sellers"] = L("avg_sell_price_retail"); d["all buyers by volume"] = L("vwavg_buy_price_lr"); d["all sellers by volume"] = L("vwavg_sell_price_lr"); d["big both"] = d["big buyers"] + d["big sellers"]; d["retail both"] = d["retail buyers"] + d["retail sellers"]
d["minus dipole"] = -d.D; d["usd"] = d.total_dollar_m.groupby(d.date).rank(pct=True); ctr = ["pos", "morn", "aft", "night", "kick", "fl", "rt", "lsp", "lme"]
def fm(x, Y, ctl, a_=None):
    o = []
    for t, a in (d if a_ is None else a_).groupby("t"):
        a = a[x + Y + ctl].dropna()
        if len(a) < 100: continue
        X = a[x + ctl].rank(pct=True).sub(.5).values; X = np.c_[X, np.ones(len(X))]; o.append(np.linalg.lstsq(X, a[Y].values.clip(-.2, .2), rcond=None)[0][:len(x)].ravel())
    o = np.array(o) * 1e4; m, t = o.mean(0), o.mean(0) / o.std(0) * len(o) ** .5; return pd.DataFrame([[f"{m[i * len(Y) + j]:6.2f} ({t[i * len(Y) + j]:5.1f})" for j in range(len(Y))] for i in range(len(x))], index=x, columns=Y)
q = d.groupby("date").D.rank(pct=True); b = (q * 10).clip(upper=9.999).fillna(-1).astype(int); z = d[["y1", "y2_5"]].sub(d[["y1", "y2_5"]].groupby(d.date).transform("mean")).clip(-.2, .2); print("decile of D: mean D (bp), next day, days 2-5 (bp):"); print(pd.concat([d.D.groupby(b).mean() * 1e4, z.groupby(b).mean() * 1e4], axis=1).round(1).T.to_string())
Y = ["y_night", "y_day", "y2_5"]
for lab, a in (("2005-2006", d[d.date < "2007"]), ("2007-2008", d[(d.date >= "2007") & (d.date < "2009")]), ("2009-2010", d[(d.date >= "2009") & (d.date < "2011")]), ("2011-2012", d[d.date >= "2011"]), ("NYSE", d[d.exchcd == 1]), ("Nasdaq", d[d.exchcd == 3]), ("biggest third by volume", d[d.usd > .67]), ("middle", d[(d.usd > .33) & (d.usd <= .67)]), ("smallest", d[d.usd <= .33])): print(f"{lab:26s}", fm(["D"], Y, ctr, a).iloc[0].to_dict())
print("parts, each alone with controls:"); print(pd.concat([fm([x], Y, ctr) for x in ("minus dipole", "big buyers", "big sellers", "big both", "retail buyers", "retail sellers", "retail both", "all buyers by volume", "all sellers by volume")]).to_string())
print("together:"); print(fm(["minus dipole", "big both", "retail both"], Y, ctr).to_string())
ac = d.sort_values(["permno", "t"]).groupby("permno").D; r = d.D.groupby(d.date).rank(pct=True) - .5; print("autocorrelation of rank D at 1, 2, 5 days:", [round(r.corr(r.groupby(d.permno).shift(k)), 3) for k in (1, 2, 5)])
