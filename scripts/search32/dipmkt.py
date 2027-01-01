"""Is the whole market top-heavy? Average dipole over stocks against the market's next night and day. 2005-2012."""
import numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
S = Path(__file__).parent; d = pd.read_parquet(S / "dip.parquet"); d["me"] = np.exp(d.lme); big = d[d.groupby("date").me.rank(ascending=False) <= 500]
def wm(a, c): return (a[c] * a.me).groupby(a.date).sum() / a.me.where(a[c].notna()).groupby(a.date).sum()
m = pd.DataFrame({"D eq": d.groupby("date").D.mean(), "D vw": wm(big, "D"), "share bottom-heavy": (d.D > 0).where(d.D.notna()).astype(float).groupby(d.date).mean(), "night": wm(big, "night"), "day": wm(big, "day"), "aft": wm(big, "aft"), "morn": wm(big, "morn"), "pos": wm(big, "pos")}); m["vol"] = m.day.rolling(20).std()
Y = pd.DataFrame({"n1": m.night.shift(-1), "d1": m.day.shift(-1), "d2": m.day.shift(-2), "r1": (m.night + m.day).shift(-1), "r2-5": sum((m.night + m.day).shift(-k) for k in range(2, 6))}) * 1e4
print(m[["D eq", "D vw"]].mul(1e4).describe().round(2).loc[["mean", "std"]].to_string()); print("autocorrelation", m["D eq"].autocorr(1).round(3), m["D vw"].autocorr(1).round(3)); print("corr with today's parts:\n", m.corr(method="spearman").iloc[:3, 3:].round(2).to_string())
for lab, (a, b) in {"2005-2012": ("2005", "2012"), "2005-2008": ("2005", "2008"), "2009-2012": ("2009", "2012")}.items():
    for x in ("D eq", "D vw", "share bottom-heavy"):
        o = {}
        for y in Y:
            z = pd.concat([Y[y], m[x], m[["morn", "aft", "pos", "night"]], m.vol], axis=1).loc[a:b].dropna(); z[x] = (z[x] - z[x].mean()) / z[x].std(); f = sm.OLS(z[y], sm.add_constant(z.drop(columns=y))).fit(cov_type="HAC", cov_kwds={"maxlags": 5}); o[y] = f"{f.params[x]:.1f} ({f.tvalues[x]:.1f})"
        print(lab, x, "bp per sd:", o)
