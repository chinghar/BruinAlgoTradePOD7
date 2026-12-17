"""E05: walk-forward ML combination of 19 CRSP characteristics (G4/H4), liquid universe, 1997-2024.
Refit each January on all earlier (feature month, next-month return) pairs whose return is realised before
the refit month. Predictions from 2002. Books: decile/quintile L/S EW; hysteresis band; prediction smoothing."""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
import lightgbm as lgb
from netspec.edge import panel, stocks, features, bt

p = panel.load("late")
p["pct"] = stocks.nyse_pct(p)
f, W = features.raw(p)
pct = stocks.wide(p, "pct")
elig = (W["prc"] >= 5) & (pct >= 0.2) & W["ret"].notna()
X = features.ranked(f, elig)
R = W["ret"]
y = (R.shift(-1).where(elig).rank(axis=1, pct=True) - 0.5).stack(future_stack=True).reindex(X.index)
months = X.index.get_level_values(0)
preds = {"ridge": [], "gbm": []}
for yr in range(2002, 2025):
    t0 = pd.Timestamp(f"{yr}-01-01")
    tr = (months < t0 - pd.offsets.MonthEnd(1)) & y.notna().values  # target month (feature month+1) < t0
    te = (months >= t0 - pd.offsets.MonthEnd(1)) & (months < pd.Timestamp(f"{yr}-12-01"))  # Dec t-1 .. Nov t
    Xtr, ytr = X[tr], y[tr]
    m1 = Ridge(alpha=1000.0).fit(Xtr, ytr)
    m2 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                           subsample=0.5, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=0).fit(Xtr, ytr)
    preds["ridge"].append(pd.Series(m1.predict(X[te]), index=X[te].index))
    preds["gbm"].append(pd.Series(m2.predict(X[te]), index=X[te].index))
    print(yr, len(Xtr), flush=True)
F = stocks.factors_monthly()
res = []
for mn, pl in preds.items():
    P = pd.concat(pl).unstack()
    P.to_frame if False else None
    P.to_pickle(panel.OUT / f"pred_e05_{mn}.pkl")
    for q in [0.1, 0.2]:
        for smooth in [0.0, 0.5]:
            S = P.ewm(alpha=1 - smooth).mean() if smooth else P
            w = stocks.book(S, S.notna(), q)
            r, o = stocks.evaluate(w, R, F, 10)
            res.append(dict(model=mn, q=q, smooth=smooth, **{k: v for k, v in r.items() if k != "betas"}))
df = pd.DataFrame(res)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
bt.log({"id": "E05", "family": "G4/H4 ML combination", "desc": "19 ranked CRSP characteristics, walk-forward annual refit (ridge a=1000, LightGBM 300x31), target next-month rank, liquid universe; decile/quintile EW L/S, smoothing 0/0.5; 10bps; alpha FF5+Mom+ST_Rev; 2002-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
