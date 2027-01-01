"""Chain of coupons: daily marks (median 14:30-15:30), same-contract changes, residual against lattice neighbours, does it come back? 2011-2015."""
import numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
O = Path(__file__).parent; d = pd.read_parquet(O / "tba_dev.parquet"); d = d[d.pd.notna()]; d["k"] = d.ag + "_" + d.term + "_" + d.cp.map("{:.2f}".format)
sm_ = d.groupby(["c", d.sd.dt.to_period("M")]).agg(s=("sd", lambda x: x.mode().iloc[0]), n=("nd", "sum")).reset_index(); d["per"] = d.sd.dt.to_period("M"); sm_ = sm_.rename(columns={"sd": "per"}); d = d.merge(sm_[["c", "per", "s", "n"]], on=["c", "per"]); d = d[d.n > 200]
days = pd.DatetimeIndex(sorted(d.d.unique())); pos = pd.Series(range(len(days)), days)
def mark(ws):
    x = d[d.w.isin(ws)]; x = x.assign(a=x["pd"] * x.nd); g = x.groupby(["k", "s", "d"]).agg(a=("a", "sum"), n=("nd", "sum")); return (g.a / g.n).where(g.n >= 3)
def front(P, lead=3):
    """price on day t and on day t+1 of the contract that is front on day t (settles at least `lead` trading days later)"""
    p = P.reset_index(name="p"); p = p.dropna(); p["t"] = p.d.map(pos); S = pd.DatetimeIndex(p.s); p["ts"] = np.searchsorted(days, S); p = p[p.ts - p.t >= lead]; f = p.sort_values("s").groupby(["k", "t"]).first().reset_index(); return f
if __name__ == "__main__":
    P = mark([29, 30]); f = front(P); allp = P.reset_index(name="p").dropna(); allp["t"] = allp.d.map(pos); idx = allp.set_index(["k", "s", "t"]).p
    f["p1"] = idx.reindex(pd.MultiIndex.from_arrays([f.k, f.s, f.t + 1])).values; f["p0"] = idx.reindex(pd.MultiIndex.from_arrays([f.k, f.s, f.t - 1])).values
    f["fwd"] = (f.p1 - f.p) * 32; f["back"] = (f.p - f.p0) * 32                                  # ticks
    F, B = f.pivot(index="t", columns="k", values="fwd"), f.pivot(index="t", columns="k", values="back"); print("days with a price:"); print(B.notna().sum().to_string()); B.to_parquet(O / "tba_B.parquet"); F.to_parquet(O / "tba_F.parquet")
    nb = {}
    for k in B:
        a, t, c = k.split("_"); c = float(c); n = [f"{a}_{t}_{c - .5:.2f}", f"{a}_{t}_{c + .5:.2f}"]; nb[k] = [x for x in n if x in B and B[x].notna().sum() > 400]
    out = []
    for k, n in nb.items():
        if len(n) < 2 or B[k].notna().sum() < 400: continue
        for lab, nn in (("coupon neighbours", n), ("one below", n[:1]), ("one above", n[1:])):
            X = B[[k] + nn].dropna(); Y = F[[k] + nn]; xx = X[nn]; G = {}                          # rolling 60-day hedge ratios, past only
            be = []
            for i in range(60, len(X)): be.append(np.linalg.lstsq(xx.values[i - 60:i], X[k].values[i - 60:i], rcond=None)[0])
            be = np.array(be); i_ = X.index[60:]; e = X[k].loc[i_] - (xx.loc[i_].values * be).sum(1); y = Y[k].reindex(i_) - (Y[nn].reindex(i_).values * be).sum(1); z = pd.concat([e, y], axis=1).dropna(); z.columns = ["e", "y"]; s5 = e.rolling(5).sum().reindex(z.index)
            m = sm.OLS(z.y, sm.add_constant(z.e)).fit(cov_type="HAC", cov_kwds={"maxlags": 5}); zz = pd.concat([s5, z.y], axis=1).dropna(); m5 = sm.OLS(zz.iloc[:, 1], sm.add_constant(zz.iloc[:, 0])).fit(cov_type="HAC", cov_kwds={"maxlags": 5}); cost = .25 * (1 + np.abs(be).sum(1).mean())
            out.append([k, lab, len(z), X[k].std(), z.e.std(), m.params.e, m.tvalues.e, m5.params.iloc[1], m5.tvalues.iloc[1], abs(m.params.e) * z.e.std() * .8, abs(m5.params.iloc[1]) * s5.std() * .8, cost])
    print(pd.DataFrame(out, columns=["coupon", "hedge", "n", "sd day", "sd resid", "b1", "t1", "b5", "t5", "gain/day 1d", "gain/day 5d", "cost one way"]).round(3).to_string(index=False))
