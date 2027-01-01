"""E03: volatility timing of factors (G1), monthly. Exposure_t = min(cap, target_var / RV_t) with RV from the
last `win` daily returns up to the month-end t; target = expanding median RV (PIT). Overlay vs unmanaged factor.
Also a netted multifactor version (equal risk). Mom excluded (its 1973-96 vol timing was seen in v10 H01)."""
import numpy as np, pandas as pd
from netspec.edge import data, bt

d = data.kf("F-F_Research_Data_Factors_daily").join(data.kf("F-F_Research_Data_5_Factors_2x3_daily")[["RMW", "CMA"]])
facs = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
res = []
for seg_name, seg in zip(["early", "late"], data.segments(d)):
    me = seg.index.to_series().groupby(seg.index.to_period("M")).max()
    mret = (1 + seg[facs]).groupby(seg.index.to_period("M")).prod() - 1  # factor excess returns, monthly
    mret.index = me.values
    for win in [21, 63]:
        rv = (seg[facs] ** 2).rolling(win, min_periods=win).mean().reindex(me.values)
        tgt = rv.expanding(24).median()
        for cap in [2.0, 1.5]:
            expo = (tgt / rv).clip(upper=cap)
            for f in facs:
                x, y = expo[f].dropna(), mret[f]
                if len(x) < 60: continue
                legs = 1 if f == "Mkt-RF" else 2
                for bps in [10, 20]:
                    pos = x.reindex(y.index)
                    net = (pos * y.shift(-1)).shift(1) - pos.diff().abs().shift(1) * legs * bps / 1e4  # pos at t earns t+1
                    net = net.dropna()
                    a, t, _ = bt.alpha(net, y.reindex(net.index).rename("u").to_frame(), 6)
                    rec = net[net.index > net.index.max() - pd.DateOffset(years=5)]
                    res.append(dict(seg=seg_name, f=f, win=win, cap=cap, bps=bps, n=len(net), sr=bt.sharpe(net, 12),
                                    sr_u=bt.sharpe(y.reindex(net.index), 12), alpha_ann=a * 12, alpha_t=t,
                                    to=float(pos.diff().abs().mean()), ret5=float(rec.sum())))
df = pd.DataFrame(res)
pd.set_option("display.width", 200)
print(df[(df.bps == 10) & (df.cap == 2.0)].round(3).to_string(index=False))
bt.log({"id": "E03", "family": "G1 vol timing", "desc": "per-factor vol-managed overlays (Mkt,SMB,HML,RMW,CMA), RV window 21/63d, cap 2/1.5, target expanding median RV; alpha vs unmanaged factor NW6; cost legs x |d exposure|",
        "n_configs": int(len(df) / 2), "results": df.round(4).to_dict("records")})
