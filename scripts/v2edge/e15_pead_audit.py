"""E15: audit of E14's SUE result: timing lags, skip-month, keep window, sub-periods, concentration, simple versions."""
import numpy as np, pandas as pd
from netspec.edge import panel, stocks, bt, ibes, pead

s, a = ibes.load("statsum", 1997, 2024), ibes.load("actu", 1997, 2024)
m = pead.surprises(s, a, pead.link())
p = panel.load("late")
p["pct"] = stocks.nyse_pct(p)
W = {c: stocks.wide(p, c) for c in ["ret", "prc", "pct", "me"]}
R, P = W["ret"], W["prc"]
F = stocks.factors_monthly()
el50 = (P >= 5) & (W["pct"] >= 0.5)
el20 = (P >= 5) & (W["pct"] >= 0.2)
res, keep_o = [], {}


def ev(tag, S, el, wt="vw", q=0.2, hold=1, start="1998-01-01"):
    S = S.copy(); S.loc[S.index < start] = np.nan
    w = stocks.book(S, el & S.notna() & R.notna(), q, W["me"] if wt == "vw" else None)
    if hold > 1: w = sum(w.shift(k).fillna(0) for k in range(hold)) / hold
    r, o = stocks.evaluate(w, R, F, 10)
    sub = {f"sr_{a_}": bt.sharpe(o["net"][(o.index >= a_) & (o.index <= b_)], 12)
           for a_, b_ in [("1998", "2007-12-31"), ("2008", "2015-12-31"), ("2016", "2024-12-31")]}
    res.append(dict(tag=tag, wt=wt, **{k: v for k, v in r.items() if k != "betas"}, **sub))
    keep_o[tag + wt] = (w, o)


for lag in [0, 1, 2, 5]:
    ev(f"lag{lag}_keep3", pead.sue_wide(m, R.index, R.columns, P, lag=lag, keep=3), el50)
ev("lag1_keep1", pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=1), el50)
ev("lag1_keep2", pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=2), el50)
ev("lag1_keep3_skip1", pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=3, skip=1), el50)
ev("lag1_keep3_ew", pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=3), el50, wt="ew")
ev("lag1_keep3_nyse20", pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=3), el20)
ev("lag1_keep3_decile", pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=3), el50, q=0.1)
# simple version: time-series surprise (actual - actual 4 quarters earlier) / price
ts = m.sort_values("pends").copy()
ts["ts"] = ts["value"] - ts.groupby("permno")["value"].shift(4)
ev("ts_sue_lag1", pead.sue_wide(ts.assign(surp=ts["ts"]).dropna(subset=["surp"]), R.index, R.columns, P, lag=1, keep=3), el50)
df = pd.DataFrame(res)
pd.set_option("display.width", 250)
print(df.round(3).to_string(index=False))
# concentration: share of gross P&L from the top 20 permnos, and from the 12 best months (main config)
w, o = keep_o["lag1_keep3vw"]
contrib = (w * R.shift(-1)).sum()
print("top20 name share of gross P&L:", round(contrib.nlargest(20).sum() / contrib.sum(), 3), "| names traded:", int((w.abs().sum() > 0).sum()))
print("12 best months share:", round(o["gross"].nlargest(12).sum() / o["gross"].sum(), 3))
print(o["net"].groupby(o.index.year).sum().round(3).to_dict())
bt.log({"id": "E15", "family": "I3 PEAD audit", "desc": "SUE (IBES): info lag 0/1/2/5 bdays after PIT known date, keep 1/2/3 months, skip-month, EW, NYSE20, decile, time-series SUE simple version; VW quintile NYSE50 base; 10bps; alpha FF5+Mom+ST_Rev; 1998-2024; subperiod net SR",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
