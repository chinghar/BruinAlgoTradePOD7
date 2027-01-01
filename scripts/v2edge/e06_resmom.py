"""E06: residual momentum (FF3 residuals, 36m window ending t; signal = sum of residuals t-11..t-1 / sd), liquid universe,
1997-2024 (signals from 2000). Variants: window of residual sum, scaling, quintile/decile, EW/VW."""
import numpy as np, pandas as pd
from netspec.edge import panel, stocks, bt

p = panel.load("late")
p["pct"] = stocks.nyse_pct(p)
R = stocks.wide(p, "ret")
W = {c: stocks.wide(p, c) for c in ["me", "prc", "pct"]}
F = stocks.factors_monthly()
X = F.reindex(R.index)[["Mkt-RF", "SMB", "HML"]]
X.insert(0, "c", 1.0)
Rex = R.sub(F.reindex(R.index)["RF"], axis=0)
sig = {k: pd.DataFrame(np.nan, index=R.index, columns=R.columns) for k in ["res12_1", "res12_1_raw", "res6_1"]}
for i in range(36, len(R)):
    Y = Rex.iloc[i - 35:i + 1].values  # months t-35..t
    ok = ~np.isnan(Y).any(0)
    if ok.sum() < 50: continue
    A = X.iloc[i - 35:i + 1].values
    B = np.linalg.lstsq(A, Y[:, ok], rcond=None)[0]
    E = Y[:, ok] - A @ B
    sd = E.std(0, ddof=4)
    cols = R.columns[ok]
    sig["res12_1"].loc[R.index[i], cols] = E[-12:-1].sum(0) / sd
    sig["res12_1_raw"].loc[R.index[i], cols] = E[-12:-1].sum(0)
    sig["res6_1"].loc[R.index[i], cols] = E[-6:-1].sum(0) / sd
lr = np.log1p(R)
sig["mom12_1"] = lr.rolling(11, min_periods=11).sum().shift(1)
elig = (W["prc"] >= 5) & (W["pct"] >= 0.2)
res = []
for sn, S in sig.items():
    S = S.copy(); S.loc[S.index < pd.Timestamp("2000-01-01")] = np.nan
    for q in [0.1, 0.2]:
        for wt in ["ew", "vw"]:
            w = stocks.book(S, elig & S.notna(), q, W["me"] if wt == "vw" else None)
            r, o = stocks.evaluate(w, R, F, 10)
            r2, _ = stocks.evaluate(w, R, F, 10, facs=("Mkt-RF", "SMB", "HML", "RMW", "CMA"))
            res.append(dict(sig=sn, q=q, wt=wt, **{k: v for k, v in r.items() if k != "betas"}, alpha_t_noMom=r2["alpha_t"], b_mom=r["betas"]["Mom"]))
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
bt.log({"id": "E06", "family": "G6 residual momentum", "desc": "FF3-residual momentum (12-1 scaled/raw, 6-1) vs raw mom12-1; liquid universe; decile/quintile EW/VW; 10bps; alpha FF5+Mom+ST_Rev and FF5 only; 2000-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
