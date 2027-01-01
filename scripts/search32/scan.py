"""Every rarely used measure against the next night and the next day, auction to auction. 2004-2012. Rank IC by day, other one-day states held fixed."""
import numpy as np, pandas as pd, sys, gc
from pathlib import Path
R = Path("data/v2/raw"); S = Path(__file__).parent; eps = 1e-9
def year(y):
    d = pd.read_parquet(R / f"micro/{y}.parquet"); p = pd.read_parquet(R / f"micro/{y - 1}.parquet") if y > 2004 else None; d = pd.concat([p[p.date >= f"{y - 1}-09-15"], d]) if p is not None else d
    o = [x for x in d if d[x].dtype == object]; d[o] = d[o].astype("float32")
    c = pd.concat([pd.read_parquet(R / f"crsp_{z}.parquet", columns=["permno", "date", "ret", "prc", "shrout"]) for z in ((y - 1, y) if y > 2004 else (y,))]); d = d.merge(c, on=["permno", "date"]).sort_values(["permno", "date"]).reset_index(drop=True); g = d.groupby("permno")
    d["day"] = (d.cprc / d.oprc - 1).clip(-.5, .5); d["night"] = ((1 + d.ret) / (1 + d.day) - 1).clip(-.5, .5); d["y_night"], d["y_day"] = g.night.shift(-1), g.day.shift(-1)
    im = lambda b, s: (d[b].fillna(0) - d[s].fillna(0)) / d.total_dollar_m; lr = lambda a, b: np.log((d[a] + eps) / (d[b] + eps)); F = {}
    F["kick at close"] = d.cprc / d.mid_4pm - 1; F["kick at open"] = d.oprc / d.mid_after_open - 1; F["morning"] = d.mid_1pm / d.mid_after_open - 1; F["afternoon"] = d.mid_4pm / d.mid_1pm - 1; F["night"] = d.night; F["close vs day average price"] = d.cprc / d.vw_price_m - 1; F["average vs volume-weighted price"] = d.avg_price_m / d.vw_price_m - 1
    F["place in day range"] = (d.cprc - d.price_low_m) / (d.price_high_m - d.price_low_m + eps); F["after-hours move"] = d.vw_price_a / d.cprc - 1; F["before-open move"] = d.vw_price_b / g.cprc.shift(1) - 1
    F["flow all"] = im("buy_dv_lr", "sell_dv_lr"); F["flow tick rule"] = im("buy_dv_tick", "sell_dv_tick"); F["flow retail"] = im("buy_dv_retail", "sell_dv_retail"); F["flow >20k"] = im("buy_dv_inst20k", "sell_dv_inst20k"); F["flow >50k"] = im("buy_dv_inst50k", "sell_dv_inst50k"); F["flow by count"] = (d.buynumtrades_lr - d.sellnumtrades_lr) / d.total_n_trades_m
    F["depth tilt day"] = (d.bestbiddepth_dollar_tw - d.bestofrdepth_dollar_tw) / (d.bestbiddepth_dollar_tw + d.bestofrdepth_dollar_tw); F["depth tilt 4pm"] = (d.nbbqty_4pm - d.nboqty_4pm) / (d.nbbqty_4pm + d.nboqty_4pm); F["depth tilt 1pm"] = (d.nbbqty_1pm - d.nboqty_1pm) / (d.nbbqty_1pm + d.nboqty_1pm)
    F["buyers' price over sellers'"] = d.vwavg_buy_price_lr / d.vwavg_sell_price_lr - 1; F["big buyers' price over big sellers'"] = d.avg_buy_price_inst50k / d.avg_sell_price_inst50k - 1; F["retail buyers' price over sellers'"] = d.avg_buy_price_retail / d.avg_sell_price_retail - 1
    Z = {"volume": d.total_dollar_m, "trade size": d.total_dollar_m / d.total_n_trades_m, "quoted spread": d.quotedspread_percent_tw, "effective spread": d.effectivespread_percent_dw, "variance": d.ivol_q + 1e-12, "lambda": d.tsignsqrtdvol1.abs() + 1e-12, "concentration": d.hindex, "outside quotes": d.n_outside_nbbo_trade / d.total_n_trades_m + 1e-3, "sweeps": d.n_iso_trade / d.total_n_trades_m + 1e-2,
         "closing auction share": d.csize * d.cprc / d.total_dollar_m + 1e-3, "opening auction share": d.osize * d.oprc / d.total_dollar_m + 1e-4, "after-hours share": d.total_dollar_a.fillna(0) / d.total_dollar_m + 1e-4, "before-open share": d.total_dollar_b.fillna(0) / d.total_dollar_m + 1e-4, "depth": d.bestbiddepth_dollar_tw + d.bestofrdepth_dollar_tw, "range": (d.price_high_m - d.price_low_m) / d.cprc + 1e-4, "retail share": (d.buy_dv_retail + d.sell_dv_retail) / d.total_dollar_m + 1e-3, "block share": (d.buy_dv_inst50k + d.sell_dv_inst50k) / d.total_dollar_m + 1e-2}
    sg = np.sign(d.day + 0)
    for k, x in Z.items():
        x = np.log(x.where(x > 0)); m = x.groupby(d.permno).transform(lambda v: v.rolling(40, min_periods=20).mean().shift(1)); F[f"abnormal {k}"] = x - m; F[f"abnormal {k} x today's sign"] = (x - m) * sg
    F["realized spread"] = d.percentrealizedspread_lr_dw; F["price impact"] = d.percentpriceimpact_lr_dw; F["variance ratio 1"] = d.var_ratio1; F["variance ratio 3"] = d.var_ratio3; F["variance ratio 5"] = d.var_ratio5
    X = pd.DataFrame({k: v.astype("float32") for k, v in F.items()}).replace([np.inf, -np.inf], np.nan); w = (d.date.dt.year == y) & d.y_night.notna() & (d.cprc >= 5) & d.date.ne(d.date.max()); return d.loc[w, ["date", "permno", "y_night", "y_day"]], X[w]
out = []
for y in range(2005, 2013):
    k, X = year(y); dt = k.date.values; A = X.groupby(dt).rank(pct=True).sub(.5).fillna(0).astype("float32"); Y = k[["y_night", "y_day"]].groupby(dt).rank(pct=True).sub(.5).fillna(0); raw = k[["y_night", "y_day"]].sub(k[["y_night", "y_day"]].groupby(dt).transform("mean")).clip(-.1, .1)
    for day, ix in pd.Series(range(len(k))).groupby(dt):
        a = A.values[ix]; b = Y.values[ix]; r = raw.values[ix]; n = len(ix)
        if n < 300: continue
        a = a - a.mean(0); ic = (a.T @ (b - b.mean(0))) / (np.sqrt((a ** 2).sum(0))[:, None] * np.sqrt(((b - b.mean(0)) ** 2).sum(0)) + eps); hi = a > np.quantile(a, .9, axis=0); lo = a < np.quantile(a, .1, axis=0); sp = np.stack([(hi * r[:, [i]]).sum(0) / np.maximum(hi.sum(0), 1) - (lo * r[:, [i]]).sum(0) / np.maximum(lo.sum(0), 1) for i in (0, 1)], 1); out.append((day, ic, sp))
    names = X.columns; print(y, len(k), end=" ", flush=True); del k, X, A, Y; gc.collect()
IC = np.stack([o[1] for o in out]); SP = np.stack([o[2] for o in out]); n = len(out); q = pd.DataFrame(index=names)
for i, l in enumerate(("night", "day")): q[f"IC {l} x1e4"] = IC[:, :, i].mean(0) * 1e4; q[f"t {l}"] = IC[:, :, i].mean(0) / IC[:, :, i].std(0) * n ** .5; q[f"top-bottom 10% {l}, bp"] = SP[:, :, i].mean(0) * 1e4
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); print("\n", q.round(1).sort_values("t night").to_string()); q.to_csv(S / "scan.csv")
