"""Wider torque book: factor alpha, worst months, autocorrelation, response by year. Daily files (today without auctions), 2005-2012."""
from wide import *
from netspec.edge import data, ratchet
def factors(): f = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).drop(columns="RF").rename(columns=str.strip); return f.dropna()
if __name__ == "__main__":
    Z1, Z3 = zc(V["D1"]), zc(V["D3"]); a = .5 ** .1; L = np.vstack([np.zeros((1, N)), a * decay(Z1, 10)[:-1]]) + Z3; c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.); W = target(L, size=1 / rc); o = trade(W); x = o.net; print(line(o)); F = factors()
    al, t, B = bt.alpha(x, F, 10); print("alpha a year", round(al * 252, 4), "t", round(t, 2), B); m = x.groupby(x.index + pd.offsets.MonthEnd(0)).sum(); print("Lo", round(ratchet.lo_sharpe(m), 2), "monthly autocorrelation 1-6", [round(m.autocorr(k), 2) for k in range(1, 7)], "daily", [round(x.autocorr(k), 3) for k in (1, 2, 3, 5, 10)])
    print("worst months", (m.sort_values()[:8] * 100).round(2).to_dict()); print("best months", (m.sort_values()[-6:] * 100).round(2).to_dict()); q = m.groupby([m.index.year, m.index.quarter]).sum().unstack() * 100; print(q.round(2).to_string())
    U = ok & np.isfinite(V["D3"]); Y1 = np.where(U, V["D3"] / sd, 0); Y1 = np.clip(Y1, *np.percentile(Y1[U], [.5, 99.5]))
    for y in range(2005, 2013): v = U & (yr == y)[:, None]; print(y, "std", round(float(Y1[v].std()), 4), "  ".join("to d%d %.2f±%.2f" % (h, *beta(Y1, 1, h, v)) for h in (1, 5, 10, 20)), flush=True)
    np.save("scratch/w4net.npy", x.to_numpy())
