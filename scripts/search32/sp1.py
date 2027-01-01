"""Mass spectrum: which trade sizes, and which hours, carry the torque; and does it survive a stop at 15:40?"""
from dpan import *
d = pd.read_parquet(HERE / "spfeat.parquet"); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k], i[k], j[k]; days = np.unique(i)
def g_(c): a = np.full((T, N), np.nan); a[i, j] = d[c].to_numpy(float); return a
U = ok & np.isfinite(g_("D_c")); V = arms(); U &= np.isfinite(V["D3"]); print("days", len(days), D[days[0]].date(), D[days[-1]].date(), "stock-days", int(U.sum())); H = ((1, 1), (2, 5), (6, 10), (2, 10))
show = lambda lab, x: print(f"{lab:34s}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(z(x, U=U), a, b, U)) for a, b in H), flush=True); cl = lambda x: np.clip(x / sd, -1.5, 1.5)
print("daily file:"); show("no auctions, to 16:00", cl(V["D3"])); print("ordinary trades:")
for c, l in (("D_f", "arm to 16:00"), ("D_c", "arm to 15:40"), ("Dlog_f", "log-size arm to 16:00"), ("Dlog_c", "log-size arm to 15:40"), ("Droot_c", "root-size arm to 15:40"), ("Dcap_c", "capped-size arm to 15:40"), ("Dtime_c", "between time blocks, to 15:40")): show(l, cl(g_(c)))
show("within time blocks, to 15:40", cl(g_("D_c") - g_("Dtime_c"))); print("by size class, share x distance below the crowd, to 15:40"); nm_ = ["under 100", "100-199", "200-399", "400-999", "1000-1999", "2000-4999", "5000-9999", "10000+"]
for k_ in range(1, 8): show(nm_[k_] + " shares", cl(g_(f"T{k_}_c")))
print("by hour"); 
for b, l in enumerate(("9:30-11", "11-13", "13-15", "15-15:30", "15:30-15:40")): show(l, cl(g_(f"B{b}_c")))
show("last 20 minutes only", cl(g_("D_f") - g_("D_c"))); show("pull: VWAP over last price, 15:40", cl(np.log(g_("W_c") / g_("last_c")))); show("size mix: share of 5000+", g_("f6_c") + g_("f7_c"))
print("correlation arm 15:40 with daily file", round(float(np.corrcoef(z(cl(g_("D_c")), U=U)[U], z(cl(V["D3"]), U=U)[U])[0, 1]), 2), "log-size", round(float(np.corrcoef(z(cl(g_("Dlog_c")), U=U)[U], z(cl(V["D3"]), U=U)[U])[0, 1]), 2))
