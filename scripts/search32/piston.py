"""Adiabatic piston: with buying and selling in balance, price drifts toward the side whose trades are fewer and bigger. Mean sell size over mean buy size, daily files 2005-2012."""
from dpan import *
c1 = ["buy_dv_lr", "sell_dv_lr", "buynumtrades_lr", "sellnumtrades_lr", "buy_dv_tick", "sell_dv_tick", "buy_dv_inst50k", "sell_dv_inst50k", "buy_dv_inst20k", "sell_dv_inst20k", "buy_dv_retail", "sell_dv_retail", "total_vol_m", "total_n_trades_m"]; I = daily(c1); X2 = {c: np.full((T, N), np.nan) for c in ("buyvol_lr", "sellvol_lr", "buynumtrades_inst50k", "sellnumtrades_inst50k", "buynumtrades_inst20k", "sellnumtrades_inst20k", "buynumtrades_retail", "sellnumtrades_retail")}
for y in range(2004, 2013):
    a = pd.read_parquet(f"data/v2/raw/micro/x{y}.parquet", columns=["date", "permno", *X2]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0)
    for c in X2: X2[c][i[k], j[k]] = a[c].astype(float).to_numpy()[k]
V = arms(); U = ok & (yr >= 2005)[:, None] & np.isfinite(V["D3"]) & (I["buynumtrades_lr"] > 20) & (I["sellnumtrades_lr"] > 20); lg = lambda a, b: np.log(np.where(a > 0, a, np.nan) / np.where(b > 0, b, np.nan))
sS, sB = X2["sellvol_lr"] / I["sellnumtrades_lr"], X2["buyvol_lr"] / I["buynumtrades_lr"]; imb = (I["buy_dv_lr"] - I["sell_dv_lr"]) / (I["buy_dv_lr"] + I["sell_dv_lr"]); nimb = (I["buynumtrades_lr"] - I["sellnumtrades_lr"]) / (I["buynumtrades_lr"] + I["sellnumtrades_lr"]); pis = lg(sS, sB)
M = {"arm, daily file": np.clip(V["D3"] / sd, -1.5, 1.5), "PISTON ln(sell size/buy size)": pis, "share imbalance (pressure)": imb, "count imbalance": nimb}
small = lambda a, b, na, nb: lg(a / na, b / nb); M["piston among trades under $50k"] = small(I["sell_dv_lr"] - I["sell_dv_inst50k"], I["buy_dv_lr"] - I["buy_dv_inst50k"], I["sellnumtrades_lr"] - X2["sellnumtrades_inst50k"], I["buynumtrades_lr"] - X2["buynumtrades_inst50k"]); M["piston among trades under $20k"] = small(I["sell_dv_lr"] - I["sell_dv_inst20k"], I["buy_dv_lr"] - I["buy_dv_inst20k"], I["sellnumtrades_lr"] - X2["sellnumtrades_inst20k"], I["buynumtrades_lr"] - X2["buynumtrades_inst20k"])
M["big-trade count, sell over buy"] = lg(X2["sellnumtrades_inst50k"] + 1, X2["buynumtrades_inst50k"] + 1)
Q = {k: z(x, U=U) for k, x in M.items()}; resid = lambda a, bs: a - sum(c * b for c, b in zip(np.linalg.lstsq(np.stack([b[U] for b in bs], 1), a[U], rcond=None)[0], bs)); Q["piston at zero imbalance"] = resid(Q["PISTON ln(sell size/buy size)"], [Q["share imbalance (pressure)"]]); Q["arm net of piston"] = resid(Q["arm, daily file"], [Q["PISTON ln(sell size/buy size)"]]); Q["piston net of arm"] = resid(Q["PISTON ln(sell size/buy size)"], [Q["arm, daily file"]])
for k, q in Q.items(): print(f"{k:34s}", "  ".join("d%d-%d %5.2f (%5.1f)" % (a, b, *slope(q, a, b, U)) for a, b in ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10))), flush=True)
print(pd.DataFrame(np.corrcoef(np.stack([q[U] for q in list(Q.values())[:7]])), list(Q)[:7]).round(2).to_string(header=False))
for k in ("PISTON ln(sell size/buy size)", "piston at zero imbalance", "piston among trades under $20k", "arm net of piston"):
    for hl in (5, 10, 20): print(f"{k:34s} hl {hl:<3}", line(trade(target(decay(Q[k], hl)), "close")), flush=True)
    print(f"{k:34s} hl 10, a day later", line(trade(target(decay(Q[k], 10)), "close", lag=1)), flush=True)
