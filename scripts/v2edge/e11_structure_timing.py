"""E11: market-timing overlays from the correlation structure of 49 KF industries (daily), monthly decisions.
States at month-end t from the last `win` days: absorption ratio (top 5 eigenvalues share, C3), its 1-month change,
entropy effective rank of C/n (C1), top-eigenvector rotation vs 1 month earlier (A5), market lag-1 autocorrelation
and variance change (F4). Exposure = 1 - k*sign-rule on the state's expanding z (PIT). Alpha vs unmanaged market."""
import numpy as np, pandas as pd
from netspec.edge import data, bt

ind = data.kf("49_Industry_Portfolios_daily")
ff = data.kf("F-F_Research_Data_Factors_daily")
res = []
for seg_name, seg in zip(["early", "late"], data.segments(ind)):
    seg = seg.dropna(axis=1, how="any")
    mkt = ff.reindex(seg.index)
    me = seg.index.to_series().groupby(seg.index.to_period("M")).max().values
    for win in [63, 126]:
        st = {}
        prev_v = None
        for t in me:
            X = seg.loc[:t].iloc[-win:]
            if len(X) < win: continue
            C = np.corrcoef(X.values.T)
            ev, V = np.linalg.eigh(C)
            ev, V = ev[::-1], V[:, ::-1]
            rho = ev / ev.sum()
            m = mkt.loc[:t, "Mkt-RF"].iloc[-win:]
            v1 = V[:, 0]
            st[t] = dict(ar=rho[:5].sum(), ent=-np.sum(rho * np.log(rho + 1e-15)),
                         rot=(1 - abs(v1 @ prev_v)) if prev_v is not None else np.nan,
                         ac1=m.autocorr(1), var_ratio=m.iloc[-21:].var() / m.var())
            prev_v = v1
        S = pd.DataFrame(st).T
        S["dar"] = S["ar"].diff()
        mret = (1 + mkt["Mkt-RF"]).groupby(seg.index.to_period("M")).prod() - 1
        mret.index = me
        for col, sign in [("ar", -1), ("dar", -1), ("ent", +1), ("rot", -1), ("ac1", -1), ("var_ratio", -1)]:
            z = (S[col] - S[col].expanding(36).mean()) / S[col].expanding(36).std()
            for rule in ["binary", "linear"]:
                expo = (1 + 0.5 * np.sign(sign * z)) if rule == "binary" else (1 + 0.5 * (sign * z).clip(-2, 2) / 2)
                expo = expo.dropna()
                y = mret.reindex(expo.index)
                net = (expo * y.shift(-1)).shift(1) - expo.diff().abs().shift(1) * 10 / 1e4
                net = net.dropna()
                a, t_, be = bt.alpha(net, y.reindex(net.index).rename("m").to_frame(), 6)
                rec = net[net.index > net.index.max() - pd.DateOffset(years=5)]
                res.append(dict(seg=seg_name, win=win, state=col, rule=rule, n=len(net), sr=bt.sharpe(net, 12),
                                sr_mkt=bt.sharpe(y.reindex(net.index), 12), alpha_ann=a * 12, alpha_t=t_,
                                to=float(expo.diff().abs().mean()), ret5=float(rec.sum())))
df = pd.DataFrame(res)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
bt.log({"id": "E11", "family": "A5/C1/C3/F4 structure timing", "desc": "market exposure 1 +/- 0.5 from expanding z of absorption ratio, its change, entropy effective rank, eigvec rotation, market AC1, variance ratio; 49 industries daily, windows 63/126; binary/linear; 10bps per unit; alpha vs market NW6",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
