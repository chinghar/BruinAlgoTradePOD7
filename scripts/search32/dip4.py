"""Where does the size-price covariance come from: inside the buys, inside the sells, or between them? And when does the push arrive: nights or days? 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path("data/v2/raw"); S = Path(__file__).parent; pd.set_option("display.width", 250); d = pd.read_parquet(S / "dip.parquet")
d = d.merge(pd.concat([pd.read_parquet(R / f"micro/x{y}.parquet") for y in range(2005, 2013)]), on=["date", "permno"]).merge(pd.concat([pd.read_parquet(R / f"micro/{y}.parquet", columns=["date", "permno", "vwavg_buy_price_lr", "vwavg_sell_price_lr", "buynumtrades_lr", "sellnumtrades_lr", "avg_buy_price_inst50k", "avg_sell_price_inst50k", "avg_buy_price_retail", "avg_sell_price_retail"]).astype({"avg_buy_price_inst50k": "float32", "avg_sell_price_inst50k": "float32", "avg_buy_price_retail": "float32", "avg_sell_price_retail": "float32"}) for y in range(2005, 2013)]), on=["date", "permno"])
ln = lambda a, b: np.log(d[a] / d[b]).clip(-.03, .03)
d["inside buys"] = ln("avg_buy_price_lr", "vwavg_buy_price_lr"); d["inside sells"] = ln("avg_sell_price_lr", "vwavg_sell_price_lr"); nb = d.buynumtrades_lr / (d.buynumtrades_lr + d.sellnumtrades_lr); vb = d.buyvol_lr / (d.buyvol_lr + d.sellvol_lr); d["between"] = ((nb - vb) * np.log(d.avg_buy_price_lr / d.avg_sell_price_lr)).clip(-.02, .02); d["flow size tilt"] = vb - nb
small = lambda s: (d[f"avg_{s}_price_lr"] * d[f"{s}numtrades_lr"] - d[f"avg_{s}_price_inst50k"] * d[f"{s}numtrades_inst50k"]) / (d[f"{s}numtrades_lr"] - d[f"{s}numtrades_inst50k"]).where(lambda x: x > 20)
d["big against small, buys"] = np.log(small("buy") / d.avg_buy_price_inst50k).clip(-.05, .05); d["big against small, sells"] = np.log(small("sell") / d.avg_sell_price_inst50k).clip(-.05, .05); d["big against small, both"] = d["big against small, buys"].fillna(0) + d["big against small, sells"].fillna(0); d["retail against all"] = (np.log(d.avg_buy_price_retail / d.av).clip(-.03, .03).fillna(0) + np.log(d.avg_sell_price_retail / d.av).clip(-.03, .03).fillna(0))
s60 = d.sort_values(["permno", "t"]).groupby("permno").D.transform(lambda x: x.rolling(60, min_periods=20).std().shift(1)); d["D / own sd"] = d.D / s60
d = d.sort_values(["permno", "t"]); g = d.groupby("permno"); dd = {}
for k in range(1, 6):
    w = g.t.shift(-k) - d.t == k; d[f"n{k}"] = g.night.shift(-k).where(w); d[f"d{k}"] = g.day.shift(-k).where(w)
ctr = ["pos", "morn", "aft", "night", "kick", "fl", "rt", "lsp", "lme"]; Y = [f"{a}{k}" for k in range(1, 6) for a in "nd"]
def fm(x, Y, ctl):
    o = []
    for t, a in d.groupby("t"):
        a = a[x + Y + ctl].dropna()
        if len(a) < 300: continue
        X = a[x + ctl].rank(pct=True).sub(.5).values; X = np.c_[X, np.ones(len(X))]; o.append(np.linalg.lstsq(X, a[Y].values.clip(-.2, .2), rcond=None)[0][:len(x)].ravel())
    o = np.array(o) * 1e4; m, t = o.mean(0), o.mean(0) / o.std(0) * len(o) ** .5; return pd.DataFrame([[f"{m[i * len(Y) + j]:5.1f} ({t[i * len(Y) + j]:4.1f})" for j in range(len(Y))] for i in range(len(x))], index=x, columns=Y)
print("bp from lowest to highest rank, controls held (t). n1 = next night, d1 = next day session, ..."); L = ["D", "D / own sd", "inside buys", "inside sells", "between", "flow size tilt", "big against small, buys", "big against small, sells", "big against small, both", "retail against all"]
print(pd.concat([fm([x], Y, ctr) for x in L]).to_string()); print("together"); print(fm(["inside buys", "inside sells", "between", "big against small, both", "retail against all"], Y[:4], ctr).to_string())
d["sum"] = sum(d.groupby("date")[x].rank(pct=True).sub(.5) * w for x, w in (("D", 1), ("big against small, both", 1), ("retail against all", 1))); print(fm(["sum"], Y, ctr).to_string())
