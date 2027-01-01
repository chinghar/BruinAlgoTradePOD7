"""Arm without both auction prints (closer to what is known at 15:40): books and lag. 2005-2012."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from law import *
d1, d3 = z(V["D1"] / sd), z(V["D3"] / sd); print("corr D1 D3", round(float(np.corrcoef(d1[ok], d3[ok])[0, 1]), 2))
lastp = np.full((T, N), np.nan)
for y in range(2004, 2013): a = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", "mid_4pm", "vw_price_m", "total_vol_m", "csize", "cprc"]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0); a = a[k]; f = lambda c: a[c].astype(float).to_numpy(); lastp[i[k], j[k]] = np.log(f("mid_4pm") / ((f("vw_price_m") * f("total_vol_m") - f("cprc") * f("csize")) / (f("total_vol_m") - f("csize"))))
zl = z(lastp / sd)
for lab, x in (("D1 (closing print inside)", d1), ("D3 (no auctions)", d3), ("D3 after last-vs-VWAP removed", d3 - (d3[ok] @ zl[ok] / (zl[ok] @ zl[ok])) * zl), ("D3 x root volume", d3 * np.nan_to_num(r, nan=1) ** .5)):
    for hl in (3, 5, 10, 20): print(f"{lab:32s} half-life {hl:<3}", line(trade(target(decay(x, hl)), "close")), flush=True)
    print(f"{lab:32s} lag 1 hl 10 ", line(trade(target(decay(x, 10)), "close", lag=1)), flush=True)
