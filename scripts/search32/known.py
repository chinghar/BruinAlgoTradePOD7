"""Is torque a known effect in disguise? Slopes of the arm after removing retail imbalance, big-trade imbalance, day return, close against VWAP, turnover, past returns, spread. Daily files, 2005-2012."""
from dpan import *
c1 = ["buy_dv_lr", "sell_dv_lr", "buy_dv_retail", "sell_dv_retail", "buy_dv_inst50k", "sell_dv_inst50k", "vw_price_m", "cprc", "oprc"]; I = daily(c1); V = arms(); U = ok & (yr >= 2005)[:, None] & np.isfinite(V["D3"]) & np.isfinite(I["buy_dv_lr"]); sh = lambda a, b: np.where(a + b > 0, (a - b) / np.maximum(a + b, 1), 0)
lag = lambda k: np.vstack([np.zeros((k, N)), cs[k:] - cs[:-k]]); q = z(np.clip(V["D3"] / sd, -1.5, 1.5), U=U)
C_ = {"retail imbalance": sh(I["buy_dv_retail"], I["sell_dv_retail"]), "share imbalance": sh(I["buy_dv_lr"], I["sell_dv_lr"]), "big-trade imbalance": sh(I["buy_dv_inst50k"], I["sell_dv_inst50k"]), "close over VWAP": np.log(I["cprc"] / I["vw_price_m"]) / sd, "today's return": ret_, "day part of return": np.nan_to_num(dd) / sd, "night part of return": np.nan_to_num(n) / sd, "5-day return": lag(5), "20-day return": lag(20), "relative volume": np.log(np.where(rel > 0, rel, 1))}
Z = {k: z(x, U=U) for k, x in C_.items()}; H = ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10)); show = lambda k, x: print(f"{k:30s}", "  ".join("d%d-%d %6.2f (%5.1f)" % (a, b, *slope(x, a, b, U)) for a, b in H), flush=True)
show("arm", q)
for k, x in Z.items(): show(k, x)
A = np.stack([x[U] for x in Z.values()], 1); b = np.linalg.lstsq(A, q[U], rcond=None)[0]; e = np.zeros((T, N)); e[U] = q[U] - A @ b; print("R2 of the arm on all known ones", round(1 - float((e[U] ** 2).mean() / (q[U] ** 2).mean()), 3), dict(zip(Z, b.round(3)))); show("arm net of all of them", z(e, U=U))
