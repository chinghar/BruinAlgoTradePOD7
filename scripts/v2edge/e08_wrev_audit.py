"""E08: audit of E07's best family: execution delay (same close vs skip a day), universe, cost."""
import pandas as pd
from netspec.edge import weekly, stocks, bt, wrev

W = wrev.frames(weekly.load("late"))
pct = wrev.nyse_pct(W)
rel = wrev.market_rv_ratio(W["ret"].index)
fw = wrev.weekly_factors()
FAC = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]
Rskip = wrev.skip_returns(W)
res = []
for un in ["crsp30", "nyse20", "top1000"]:
    el = wrev.universe(W, un, pct)
    for lv in [True, False]:
        S = wrev.signal(W, el, lowvol=lv)
        w0 = stocks.book(S, el & S.notna(), 0.1)
        for regime in ["all", "rv>med", "scale"]:
            mult = {"all": 1.0, "rv>med": (rel > 1).astype(float), "scale": rel.clip(0, 3)}[regime]
            w = w0.mul(mult, axis=0)
            for ex, Rx in [("close", W["ret"]), ("skip1d", Rskip)]:
                for bps in [10, 20]:
                    o = bt.run(w, Rx, bps)
                    o = o[o.index > pd.Timestamp("1998-01-01")]
                    a, t, _ = bt.alpha(o["net"], fw.reindex(o.index)[FAC], 4)
                    rec = o["net"][o.index > o.index.max() - pd.DateOffset(years=5)]
                    res.append(dict(univ=un, lowvol=lv, regime=regime, exec=ex, bps=bps, sr_g=bt.sharpe(o["gross"], 52),
                                    sr=bt.sharpe(o["net"], 52), ann=o["net"].mean() * 52, to=o["turnover"].mean(),
                                    alpha_ann=a * 52, alpha_t=t, ret5=float(rec.sum())))
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
bt.log({"id": "E08", "family": "F3 audit", "desc": "E07 decile family: universe crsp30/nyse20/top1000 x lowvol on/off x regime all/rv>med/scale x exec same-close/skip-1-day x 10/20bps; 1998-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
