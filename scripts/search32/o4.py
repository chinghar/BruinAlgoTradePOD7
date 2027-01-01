"""Heat measured by the usual day (mean absolute move, earnings days left out) against heat measured by squares; quake share; forecast of window volatility taught on stock moves only, then read on straddles."""
from o1 import *
from o2 import Z as Z0, ic, book, sh
import statsmodels.api as sm
A_ = np.where(Q2, np.nan, np.abs(rc)) * (np.pi / 2) ** .5; Ma = {n: ro(A_, n, k) * 252 ** .5 for n, k in ((5, 3), (21, 10), (63, 30), (126, 60), (252, 150))}; md = {n: pd.DataFrame(np.where(Q2, np.nan, np.abs(rc))).rolling(n, min_periods=n // 2).median().to_numpy() / .6745 * 252 ** .5 for n in (63, 252)}
Z = Z0.copy(); I = np.array([sig[t] for t in Z.t]); J = np.searchsorted(names, Z.permno); liv = Z.liv.to_numpy()
for n in Ma: Z[f"m{n}"] = np.log(np.maximum(Ma[n][I, J], .01)) - liv
for n in md: Z[f"q{n}"] = np.log(np.maximum(md[n][I, J], .01)) - liv
# realised volatility of the window: days after entry up to exit
cs2 = np.cumsum(np.nan_to_num(rc) ** 2, 0); en = np.array([D.get_loc(s["entry"]) for s in S.values()]); ex = np.array([D.get_loc(s["exit"]) for s in S.values()]); pos = {t: k for k, t in enumerate(S)}; c = Z.t.map(pos).to_numpy(); Z["rv"] = .5 * np.log(np.maximum((cs2[ex[c], J] - cs2[en[c], J]) / np.maximum(ex[c] - en[c], 1) * 252, 1e-4)) - liv; Z["n_"] = ex[c] - en[c]
Z.to_parquet(H / "strad_feat2.parquet"); E, L = Z.yr <= 2005, Z.yr > 2005
for k in ("v63", "d63", "m63", "q63", "v252", "d252", "m252", "q252", "m21", "m126", "m5", "bud63", "rv"): print(k, "IC 98-05 %.3f (t %.1f)  06-12 %.3f (t %.1f)" % (*ic(Z[E][k], Z[E]), *ic(Z[L][k], Z[L])))
