"""Risk of the law's book: factor betas, average-straddle beta, Lo Sharpe, halves; lag of one more day; shuffled shock memory."""
from q10 import *
import sys as _s; _s.path.insert(0, "scripts/kick"); import run as KR; from netspec.edge import bt, ratchet
six = ["b", "aftershock", "quake due", "none due", "fall", "far"]; A_ = np.load(H / "q11.npz")["A"]; v = np.isfinite(A_); z = Z[v]; o = book2(z, .6 * A_[v]); f = KR.factors(); days = pd.DatetimeIndex(sorted(z.date.unique())); g = z.groupby("fri").date.min(); rows = {}
for fr in o.index: s = f[(f.index > g[fr]) & (f.index <= fr)]; rows[fr] = s.sum()
F = pd.DataFrame(rows).T; F["straddle"] = z.groupby(["fri", "t"]).y.mean().groupby("fri").mean(); m1, m2 = bt.alpha(o.net, F, 4), bt.alpha(o.net, F[["straddle"]], 4)
print("alpha a cycle %.4f t %.1f" % m1[:2], m1[2]); print("only average straddle: alpha %.4f t %.1f" % m2[:2], m2[2], "corr", round(o.net.corr(F.straddle), 2)); print("Sharpe", round(sh(o.net), 2), "Lo", round(ratchet.lo_sharpe(o.net), 2), "DSR 1400:", round(KR.dsr(o.net, 1400), 4), "net of straddle beta", round(sh(o.net - m2[2]["straddle"] * F.straddle), 2)); e = o.net.cumsum(); print("max drawdown", round((e - e.cummax()).min(), 3), "worst", o.net.nsmallest(5).round(3).to_dict(), "share of winning cycles", round((o.net > 0).mean(), 2))
