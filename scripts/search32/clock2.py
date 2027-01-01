"""Clock centre from ten-minute bins (2012): does the price go to the clock centre, the crowd centre or the centre of mass? Cut at 15:40 and full day."""
from centres import *
def bl(f, cut):
    d = rd(f); b = [c for c in d.columns if c in ("b", "t", "bin", "k")][0]; d = d[d[b] < cut]; d["m"] = d.p; d["P"] = d.p * d.n; d["pv"] = d.pv * d.v.astype(float); o = d.sort_values(b).groupby("permno").agg(n=("n", "sum"), P=("P", "sum"), v=("v", "sum"), W=("pv", "sum"), clock=("m", "mean"), last=("m", "last")).reset_index(); o["crowd"] = o.P / o.n; o["mass"] = o.W / o.v; o["date"] = d.date.iloc[0]; return o
for cut, lab in ((37, "to 15:40"), (39, "to 16:00")):
    with ThreadPoolExecutor(4) as ex_: o = pd.concat(ex_.map(lambda f: bl(f, cut), [f for f in sorted(pathlib.Path("data/v2/raw/bins").glob("*.parquet")) if f.stat().st_size > 1000]), ignore_index=True)
    i, j = D.get_indexer(o.date), ids.get_indexer(o.permno.astype(int)); k = (i >= 0) & (j >= 0); C = {}
    for c in ("clock", "crowd", "mass", "last"): a = np.full((T, N), np.nan); a[i[k], j[k]] = o[c].to_numpy()[k]; C[c] = a
    W = ok & np.isfinite(C["clock"]) & (C["last"] > 0); out(f"2012 bins {lab}, {len(np.unique(i[k]))} days", ["clock over crowd", "crowd over mass", "mass over last"], [clip(np.log(C["clock"] / C["crowd"]), W), clip(np.log(C["crowd"] / C["mass"]), W), clip(np.log(C["mass"] / C["last"]), W)], W)
