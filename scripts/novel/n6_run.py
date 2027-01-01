"""N6: fluctuation-dissipation violation. Per stock, over the trailing 756 days (pairs complete by month end m):
b_ord = slope of next-5-day residual sum on z_t (= residual / lagged 252d sd) on ordinary days,
b_shock = same on volume-shock days ($vol > 2 x median of prior 60 days). D = b_shock - b_ord (FDT: D = 0).
Trading in month m+1: a shock at close t opens a 5-day position w ~ signal * z_t (decided at t, exec lag 1)."""
import json

import numpy as np
import pandas as pd

from netspec.edge import bt
from netspec.novel import evalx, prep

d = prep.load()
E, R, F, U, DV = d["E"], d["Ru"], d["F"], d["U"], d["DVu"]
dates = E.index
sd = E.rolling(252, min_periods=120).std().shift(1)
Z = (E / sd).clip(-10, 10)
med = DV.rolling(60, min_periods=40).median().shift(1)
S = (DV > 2 * med) & Z.notna()
O = (~S) & Z.notna() & med.notna()
Y5 = Z.fillna(0.0)[::-1].rolling(5).sum()[::-1].shift(-1)  # sum z_{t+1..t+5}
zy, zz = (Z * Y5), Z ** 2


def roll(mask, X):
    # pair (t, t+1..t+5) is known at t+5: shift by 5, then 756-day rolling sum
    return X.where(mask).shift(5).rolling(756, min_periods=300).sum()


b_sh = roll(S, zy) / roll(S, zz)
b_or = roll(O, zy) / roll(O, zz)
n_sh = S.shift(5).rolling(756, min_periods=300).sum()
ends = dates.to_series().groupby(dates.to_period("M")).max()
mon = pd.Series(dates.to_period("M"), index=dates)
prev_end = mon.map(lambda p: ends.get(p - 1, pd.NaT))
D = (b_sh - b_or).where(n_sh >= 20)
Dm = D.reindex(prev_end.values).set_axis(dates)  # month m+1 uses D estimated at end of month m
Bsh = b_sh.where(n_sh >= 20).reindex(prev_end.values).set_axis(dates)
elig = U & S & Z.notna()
diag = {}
# out-of-sample check of the FDT violation: does D predict the realised post-shock continuation?
real = (Y5 * Z).where(elig)
xs = pd.DataFrame({"D": Dm.where(elig).stack(), "real": real.stack(), "Dz": (Dm * 0 + 1).where(elig).stack()}).dropna()
diag["n_shock_events"] = int(len(xs))
diag["D_mean"] = float(xs["D"].mean())
diag["slope_real_on_D"] = float(np.polyfit(xs["D"].clip(-2, 2), xs["real"].clip(-50, 50), 1)[0])
diag["real_mean_hotD<0"] = float(xs.loc[xs.D < 0, "real"].mean())
diag["real_mean_coldD>0"] = float(xs.loc[xs.D > 0, "real"].mean())
print("diag", diag)


def book(sig):
    s = sig.where(elig).fillna(0.0)
    W = s.rolling(5, min_periods=1).sum()  # each event held 5 days
    W = W.where(U, 0.0)
    W = W.sub(W.where(W != 0).mean(1), axis=0).where(W != 0, 0.0)
    return evalx.norm_gross(W)


out = {}
for lab, sig in [("volshock_rev_all", -Z), ("N6_D_scaled", (Dm.clip(upper=0)) * Z.abs().pow(0) * Z),
                 ("N6_hot_only_rev", -Z.where(Dm < 0)), ("N6_cold_only_rev", -Z.where(Dm >= 0)),
                 ("N6_bshock_fc", Bsh * Z)]:
    out[lab] = evalx.summary(book(sig), R, F, lab)
bt.log(dict(id="N6", family="N6 FDT violation", desc="per-stock shock vs ordinary continuation slopes; 756d; event books held 5d",
            n_configs=len(out), diag=diag, results=out))
json.dump(dict(diag=diag, results=out), open("reports_v2/n6_result.json", "w"), indent=1, default=float)
