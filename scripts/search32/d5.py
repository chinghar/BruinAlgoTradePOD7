"""Auction prints as levers: share of the day's volume in the opening (closing) print times its distance from the day's average price. 2005-2012, daily files."""
from dpan import *
V = arms(); I = daily(["avg_price_m", "total_vol_m", "oprc", "osize", "cprc", "csize", "vw_price_m"]); P_ = I["avg_price_m"]; Vt = I["total_vol_m"]; U = ok & (yr >= 2005)[:, None] & np.isfinite(P_)
xo, xc = np.log(P_ / I["oprc"]) / sd, np.log(P_ / I["cprc"]) / sd; so, sc = np.clip(I["osize"] / Vt, 0, .3), np.clip(I["csize"] / Vt, 0, .3); ro = so / pd.DataFrame(so).rolling(20, min_periods=5).median().shift().to_numpy()
M = {"D0 all prints": np.clip(V["D0"] / sd, -1.5, 1.5), "D3 no auctions": np.clip(V["D3"] / sd, -1.5, 1.5), "opening lever": so * np.clip(xo, -3, 3), "closing lever": sc * np.clip(xc, -3, 3), "distance from open": np.clip(xo, -3, 3), "opening share": so, "share x sign": so * np.sign(xo), "second copies": np.clip((V["D3"] - 0) / sd, -1.5, 1.5) - 0}
del M["second copies"]; Q = {k: z(x) for k, x in M.items()}
for k, q in Q.items(): print(f"{k:20s}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(q, a, b, U)) for a, b in ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10))), flush=True)
print(pd.DataFrame(np.corrcoef(np.stack([q[U] for q in Q.values()])), list(Q)).round(2).to_string(header=False))
for ex_, l in ((3, "Nasdaq"), (1, "NYSE")): e = U & (ex == ex_); print(l, "D3", *("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(Q["D3 no auctions"], a, b, e)) for a, b in ((1, 1), (2, 10), (11, 20))), "| opening lever", *("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(Q["opening lever"], a, b, e)) for a, b in ((1, 1), (2, 10), (11, 20))))
for k in ("D3 no auctions", "opening lever", "closing lever"): print(k, "lag 1, half-life 10", line(trade(target(decay(Q[k], 10)), "close", lag=1)), flush=True)
