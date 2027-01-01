"""The day's trades as masses along the price axis: centre of mass (volume-weighted price) against centre of count (plain average), auctions taken out. 2005-2012."""
import numpy as np, pandas as pd, sys
from pathlib import Path
R = Path("data/v2/raw"); S = Path(__file__).parent; C = ["date", "permno", "cprc", "csize", "oprc", "osize", "mid_1pm", "mid_4pm", "mid_after_open", "vw_price_m", "avg_price_m", "total_dollar_m", "total_vol_m", "total_n_trades_m", "price_low_m", "price_high_m", "buy_dv_lr", "sell_dv_lr", "buy_dv_retail", "sell_dv_retail", "quotedspread_percent_tw", "ivol_q"]
d = pd.concat([pd.read_parquet(R / f"micro/{y}.parquet", columns=C) for y in range(2004, 2013)], ignore_index=True); d[["buy_dv_retail", "sell_dv_retail"]] = d[["buy_dv_retail", "sell_dv_retail"]].astype("float32").fillna(0)
c = pd.concat([pd.read_parquet(R / f"crsp_{y}.parquet", columns=["permno", "date", "ret", "shrout", "prc"]) for y in range(2004, 2013)]); d = d.merge(c, on=["permno", "date"]).sort_values(["permno", "date"]).reset_index(drop=True)
days = np.sort(d.date.unique()); d["t"] = np.searchsorted(days, d.date.values); d["day"] = (d.cprc / d.oprc - 1).clip(-.5, .5); d["night"] = ((1 + d.ret) / (1 + d.day) - 1).clip(-.5, .5)
v = d.total_vol_m.astype("float64") - d.csize.fillna(0) - d.osize.fillna(0); dol = d.total_dollar_m.astype("float64") - d.csize.fillna(0).astype("float64") * d.cprc - d.osize.fillna(0).astype("float64") * d.oprc; n = d.total_n_trades_m - 2
d["vw"] = dol / v.where(v > 0); d["av"] = (d.avg_price_m.astype("float64") * d.total_n_trades_m - d.cprc - d.oprc) / n.where(n > 20); rng = (d.price_high_m - d.price_low_m).where(lambda x: x > 0)
d["D"] = (np.log(d.av / d.vw)).clip(-.02, .02); d["Dr"] = ((d.av - d.vw) / rng).clip(-.5, .5); d["Draw"] = np.log(d.avg_price_m / d.vw_price_m).clip(-.02, .02); d["pos"] = np.log(d.cprc / d.av).clip(-.1, .1); d["morn"] = np.log(d.mid_1pm / d.mid_after_open).clip(-.2, .2); d["aft"] = np.log(d.mid_4pm / d.mid_1pm).clip(-.2, .2); d["kick"] = (d.cprc / d.mid_4pm - 1).clip(-.01, .01); d["fl"] = ((d.buy_dv_lr - d.sell_dv_lr) / d.total_dollar_m).clip(-1, 1); d["rt"] = ((d.buy_dv_retail - d.sell_dv_retail) / d.total_dollar_m).clip(-.1, .1); d["lsp"] = np.log(d.quotedspread_percent_tw.clip(lower=1e-5)); d["lme"] = np.log(d.prc.abs() * d.shrout); d["lv"] = np.log(d.ivol_q.astype("float32").clip(lower=1e-9)) if d.ivol_q.notna().any() else 0
g = d.groupby("permno"); nx = lambda x, k=1: g[x].shift(-k).where(g.t.shift(-k) - d.t == k); d["y_night"], d["y_day"] = nx("night"), nx("day"); lr = np.log1p(d.ret.clip(-.9, 3)); d["cum"] = lr.groupby(d.permno).cumsum(); g = d.groupby("permno")
for h in (1, 2, 5, 10, 20): d[f"y{h}"] = (g.cum.shift(-h) - d.cum).where(g.t.shift(-h) - d.t == h)
d["y2_5"] = d.y5 - d.y1; d["y6_20"] = d.y20 - d.y5; d = d[(d.cprc >= 5) & (d.date >= "2005-01-01")]; d.to_parquet(S / "dip.parquet"); print("rows", len(d), "| sd of D bp", round(d.D.std() * 1e4, 1), "| corr of D with", d[["D", "Draw", "pos", "morn", "aft", "day", "night", "fl", "rt"]].corr(method="spearman").D.round(3).to_dict())
ctr = ["pos", "morn", "aft", "night", "kick", "fl", "rt", "lsp", "lme"]; Y = ["y_night", "y_day", "y1", "y2_5", "y6_20"]
def fm(x, Y, ctl):
    o = []
    for t, a in d.groupby("t"):
        a = a[[x] + Y + ctl].dropna()
        if len(a) < 300: continue
        X = a[[x] + ctl].rank(pct=True).sub(.5).values; X = np.c_[X, np.ones(len(X))]; yy = a[Y].values.clip(-.2, .2); o.append(np.r_[np.linalg.lstsq(X, yy, rcond=None)[0][0], a.index.size])
    o = np.array(o)[:, :-1] * 1e4; return pd.Series({y: f"{o[:, i].mean():6.2f} ({o[:, i].mean() / o[:, i].std() * len(o) ** .5:5.1f})" for i, y in enumerate(Y)})
pd.set_option("display.width", 220); print("bp from lowest to highest rank (t):"); print(pd.DataFrame({f"{x}{' + controls' if k else ''}": fm(x, Y, k) for x in ("D", "Dr", "Draw") for k in ([], ctr)}).T.to_string())
