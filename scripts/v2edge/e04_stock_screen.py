"""E04: stock-level signal screen, 1997-2024, monthly quintile books, EW and VW, two universes."""
import numpy as np, pandas as pd
from netspec.edge import panel, stocks, bt

p = panel.load("late")
p["pct"] = stocks.nyse_pct(p)
R = stocks.wide(p, "ret")
W = {c: stocks.wide(p, c) for c in ["ret", "r5", "maxret", "vold", "illiq", "turn", "me", "prc", "pct", "dvol"]}
F = stocks.factors_monthly()
lr = np.log1p(R)
sig = {
    "rev1": -R, "rev_w": -W["r5"],
    "mom12_1": lr.rolling(11, min_periods=11).sum().shift(1),
    "seas": sum(R.shift(12 * k - 1).fillna(0) for k in range(1, 11)) / sum(R.shift(12 * k - 1).notna() for k in range(1, 11)).replace(0, np.nan),
    "max": -W["maxret"], "ivol": -W["vold"], "illiq": W["illiq"], "turn": -W["turn"],
}
univ = {"liquid": (W["prc"] >= 5) & (W["pct"] >= 0.2), "small_liq": (W["prc"] >= 5) & (W["pct"] >= 0.1) & (W["pct"] < 0.5)}
cost = {"liquid": 10, "small_liq": 25}
res = []
for sn, S in sig.items():
    for un, el in univ.items():
        for wt in ["ew", "vw"]:
            w = stocks.book(S, el & S.notna(), 0.2, W["me"] if wt == "vw" else None)
            r, _ = stocks.evaluate(w, R, F, cost[un])
            res.append(dict(sig=sn, univ=un, wt=wt, bps=cost[un], **{k: v for k, v in r.items() if k != "betas"}))
            print(res[-1] | {}, flush=True) if False else None
df = pd.DataFrame(res)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
bt.log({"id": "E04", "family": "I1 stock screen", "desc": "quintile L/S on rev1, weekly rev, mom12-1, same-month seasonality(10y), MAX, ivol, Amihud, turnover; liquid (price>=5, NYSE pct>=20%, 10bps) and small-liquid (NYSE pct 10-50%, 25bps); EW/VW; alpha FF5+Mom+ST_Rev NW6; 1997-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
