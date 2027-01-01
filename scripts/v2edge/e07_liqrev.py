"""E07 (F3): weekly reversal, liquid universe, 1997-2024, traded more/only when liquidity is scarce.
Signals: -(r_i - industry mean) last week (SIC2), optionally only low-abnormal-volume moves.
Regime: market RV (21d, KF daily) vs its expanding median known at t. Decile/quintile EW, held 1 week (or 2-wk overlap)."""
import numpy as np, pandas as pd
from netspec.edge import weekly, stocks, data, bt

p = weekly.load("late")
p["sic2"] = (p["sic"] // 100).astype("Int64")
W = {c: p.pivot(index="week", columns="permno", values=c) for c in ["ret", "prc", "me", "dv", "sic2"]}
R = W["ret"]
# liquid: price >= 5 and market cap above the 30th percentile of the week's cross-section (approx NYSE 20th pct)
mecut = W["me"].quantile(0.3, axis=1)
elig = (W["prc"] >= 5) & W["me"].ge(mecut, axis=0) & R.notna()
long_ = R.where(elig).stack().rename("r").to_frame().join(W["sic2"].stack().rename("s"))
ind = long_.groupby([long_.index.get_level_values(0), "s"])["r"].transform("mean")
resid = (long_["r"] - ind).unstack()
abv = W["dv"] / W["dv"].shift(1).rolling(20, min_periods=10).mean()
d = data.kf("F-F_Research_Data_Factors_daily")
d = d[d.index >= "1997-01-01"]
rv = (d["Mkt-RF"] ** 2).rolling(21).mean().resample("W-FRI").last()
rv.index = rv.index.normalize()
rel = (rv / rv.expanding(52).median()).reindex(R.index)
fw = (1 + data.kf("F-F_Research_Data_Factors_daily").join(data.kf("F-F_Research_Data_5_Factors_2x3_daily")[["RMW", "CMA"]])
      .join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))).resample("W-FRI").prod() - 1
fw.columns = [c.strip() for c in fw.columns]
fw.index = fw.index.normalize()
sigs = {"rev_ind": -resid, "rev_ind_lowvol": (-resid).where(abv < 1.0), "rev_ind_volscaled": -resid / abv.clip(0.25, 4)}
res = []
for sn, S in sigs.items():
    for q in [0.1, 0.2]:
        w0 = stocks.book(S, elig & S.notna(), q)
        for regime in ["all", "rv>med", "rv>1.5med", "scale"]:
            mult = {"all": 1.0, "rv>med": (rel > 1).astype(float), "rv>1.5med": (rel > 1.5).astype(float),
                    "scale": rel.clip(0, 3)}[regime]
            for hold in [1, 2]:
                w = w0.mul(mult, axis=0) if regime != "all" else w0
                if hold == 2: w = (w + w.shift(1).fillna(0)) / 2
                o = bt.run(w, R, 10)
                o = o[o.index > pd.Timestamp("1998-01-01")]
                a, t, _ = bt.alpha(o["net"], fw.reindex(o.index)[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]], 4)
                rec = o["net"][o.index > o.index.max() - pd.DateOffset(years=5)]
                res.append(dict(sig=sn, q=q, regime=regime, hold=hold, n=len(o), active=float((w.abs().sum(axis=1) > 0).mean()),
                                sr_g=bt.sharpe(o["gross"], 52), sr=bt.sharpe(o["net"], 52), ann=o["net"].mean() * 52,
                                to=o["turnover"].mean(), alpha_ann=a * 52, alpha_t=t, ret5=float(rec.sum())))
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
bt.log({"id": "E07", "family": "F3 liquidity-conditional reversal", "desc": "weekly SIC2-adjusted reversal (all / low abnormal volume / volume-scaled), decile/quintile EW, regimes all / RV>median / RV>1.5 median / scaled by RV ratio, hold 1 or 2 weeks; liquid (price>=5, ME>=30th pct); 10bps; alpha FF5+Mom+ST_Rev weekly NW4; 1998-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
