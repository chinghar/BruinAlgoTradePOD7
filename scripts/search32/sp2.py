"""Spectrum days again with more of them: slow part (between time blocks), fast part (inside blocks), and big trades only. Plus the same split on the 2012 ten-minute bins."""
from dpan import *
d = pd.read_parquet(HERE / "spfeat.parquet"); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k], i[k], j[k]; days = np.unique(i)
def g_(c): a = np.full((T, N), np.nan); a[i, j] = d[c].to_numpy(float); return a
V = arms(); U = ok & np.isfinite(g_("D_c")) & np.isfinite(V["D3"]); print("days", len(days), "stock-days", int(U.sum())); H = ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10)); cl = lambda x: np.clip(x / sd, -1.5, 1.5)
show = lambda lab, x, W=U: print(f"{lab:38s}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(z(x, U=W), a, b, W)) for a, b in H), flush=True)
fast = g_("D_c") - g_("Dtime_c"); show("daily file, no auctions, to 16:00", cl(V["D3"])); show("arm to 15:40", cl(g_("D_c"))); show("slow part", cl(g_("Dtime_c"))); show("fast part", cl(fast)); show("fast part, not scaled by sd", fast); show("daily file net of slow part", cl(V["D3"] - g_("Dtime_c")))
Lg = P["cap"].to_numpy() > np.nanmedian(np.where(ok, P["cap"].to_numpy(), np.nan), 1, keepdims=True); show("fast part, larger half", cl(fast), U & Lg); show("fast part, smaller half", cl(fast), U & ~Lg); show("fast part, NYSE", cl(fast), U & (ex != 3)); show("fast part, Nasdaq", cl(fast), U & (ex == 3))
for a, b in ((2005, 2006), (2007, 2009), (2010, 2012)): W = U & ((yr >= a) & (yr <= b))[:, None]; (W.sum() > 2000) and show(f"fast part {a}-{b}", cl(fast), W)
x = z(cl(fast), U=U)[U]; print("std in bp: arm", round(float(np.nanstd(g_('D_c')[U]) * 1e4), 2), "slow", round(float(np.nanstd(g_('Dtime_c')[U]) * 1e4), 2), "fast", round(float(np.nanstd(fast[U]) * 1e4), 2), "corr fast with daily file", round(float(np.corrcoef(x, z(cl(V['D3']), U=U)[U])[0, 1]), 2))
