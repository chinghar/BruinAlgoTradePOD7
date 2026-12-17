"""E09 (I3 proxy): predicted earnings-announcement months from quarterly volume seasonality (CRSP only).
signal_t = mean log turnover at lags 2,5,8,11 (months t+1-3k) minus mean log turnover over lags 0..11 not in that set.
Long high (announcement expected in t+1), short low. Monthly, 1998-2024."""
import numpy as np, pandas as pd
from netspec.edge import panel, stocks, bt

p = panel.load("late")
p["pct"] = stocks.nyse_pct(p)
W = {c: stocks.wide(p, c) for c in ["ret", "turn", "prc", "pct", "me"]}
R, lt = W["ret"], np.log(W["turn"].where(W["turn"] > 0))
on = [2, 5, 8, 11]
off = [l for l in range(12) if l not in on]
S1 = sum(lt.shift(l) for l in on) / 4 - sum(lt.shift(l) for l in off) / 8
S2 = lt.shift(2) - (sum(lt.shift(l) for l in [0, 1, 3, 4]) / 4)   # one quarter only
F = stocks.factors_monthly()
res = []
for un, el, bps in [("crsp_liq", (W["prc"] >= 5) & (W["pct"] >= 0.1), 15), ("nyse20", (W["prc"] >= 5) & (W["pct"] >= 0.2), 10),
                    ("nyse50", (W["prc"] >= 5) & (W["pct"] >= 0.5), 10)]:
    for sn, S in [("seas4q", S1), ("seas1q", S2)]:
        for q in [0.1, 0.2, 0.33]:
            for wt in ["ew", "vw"]:
                w = stocks.book(S, el & S.notna() & R.notna(), q, W["me"] if wt == "vw" else None)
                r, o = stocks.evaluate(w, R, F, bps)
                res.append(dict(univ=un, sig=sn, q=q, wt=wt, bps=bps, **{k: v for k, v in r.items() if k != "betas"}))
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
bt.log({"id": "E09", "family": "I3 announcement premium (volume-seasonality proxy)", "desc": "log-turnover at lags 2,5,8,11 vs other lags (4q) or lag 2 vs 0,1,3,4 (1q); universes NYSE pct>=10% (15bps) />=20% / >=50% (10bps); decile/quintile/tercile; EW/VW; alpha FF5+Mom+ST_Rev; 1998-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
