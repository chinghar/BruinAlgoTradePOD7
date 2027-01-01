"""Off-market prints: which kind, which time, and how far from the day's price forecasts later returns?"""
from dpan import *
d, days = prints(); I = daily(["avg_price_m", "vw_price_m", "price_high_m", "price_low_m", "total_vol_m", "oprc", "cprc"]); print("days", len(days), D[days[0]].date(), D[days[-1]].date(), "prints", len(d)); ref = I["avg_price_m"][d.i, d.j]; V_ = I["total_vol_m"][d.i, d.j]; hi, lo = I["price_high_m"][d.i, d.j], I["price_low_m"][d.i, d.j]; s0 = sd[d.i, d.j]
d["x"] = np.log(ref / d.p) / s0; d["m"] = d.v / V_; good = np.isfinite(d.x) & np.isfinite(d.m) & (np.abs(d.x) < 8); d = d[good].copy(); d["out"] = ((d.p > hi[good] * 1.0005) | (d.p < lo[good] * .9995)); U = ok.copy(); U[~np.isin(np.arange(T), days)] = False; U &= np.isfinite(I["avg_price_m"]); t_ = d.groupby("k").agg(n=("v", "size"), usd=("v", "sum"), size=("v", "median"), dist=("x", lambda q: q.abs().median()), outside=("out", "mean")); t_.index = [KN[q] for q in t_.index]; print(t_.round(3).to_string())
H = ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10))
def show(lab, s): x = grid(d[s], np.clip(d.m[s], 0, .5) * np.clip(d.x[s], -3, 3)); c = np.abs(x[U]) > 0; q = z(x); print(f"{lab:44s} {c.mean():5.2f}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(q, a, b, U)) for a, b in H), flush=True)
print("share of stock-days with a print; later return in % of a daily sd per one sd of mass x distance below the crowd"); show("all", d.v > 0); show("all, 5,000 shares or more, 9:30-16:00", (d.v >= 5000) & d.t.isin([1, 2]))
for k in KN: show(KN[k], d.k == k)
for t in TN: show("average price, " + TN[t], (d.k == 1) & (d.t == t))
for t in (1, 2, 3): show("derivatively priced, " + TN[t], (d.k == 2) & (d.t == t))
show("inside the day's range", ~d.out); show("outside the day's range", d.out); show("average price, inside range", (d.k == 1) & ~d.out); show("average price, outside range", (d.k == 1) & d.out); show("other kinds, outside range", (d.k != 1) & d.out)
