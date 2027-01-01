"""At which time scale does the arm forecast? Nested gaps: inside a minute, 5 minutes, 30 minutes, the whole day; all trades and big trades (10,000 shares or more)."""
from dpan import *
def scal():
    F = [f for f in sorted(pathlib.Path("data/v2/raw/scal").glob("*.parquet")) if f.stat().st_size > 500]
    with ThreadPoolExecutor(4) as ex_: d = pd.concat(ex_.map(rd, F), ignore_index=True)
    d["i"], d["j"] = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); d = d[(d.i >= 0) & (d.j >= 0)].drop_duplicates(["i", "j"]); G = {}
    for c in ("n", "p", "v", "vw", "a1", "a5", "a30", "bv", "bvw", "b1", "b5", "b30", "last", "first"): a = np.full((T, N), np.nan); a[d.i, d.j] = d[c].to_numpy(float); G[c] = a
    return G, np.unique(d.i)
cl = lambda x: np.clip(x / sd, -1.5, 1.5); H = ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10))
def show(lab, x, W): print(f"{lab:38s}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(z(x, U=W), a, b, W)) for a, b in H), flush=True)
if __name__ == "__main__":
    G, days = scal(); V = arms(); DD = np.log(G["p"] / G["vw"]); U = ok & np.isfinite(DD) & np.isfinite(V["D3"]); print("days", len(days), D[days[0]].date(), D[days[-1]].date(), "stock-days", int(U.sum())); b0 = lambda c: np.nan_to_num(G[c]); Bt = np.nan_to_num(G["bv"] / G["v"] * np.log(G["p"] / G["bvw"]))
    for lab, x in {"daily file to 16:00": V["D3"], "whole arm to 15:40": DD, "inside a minute": G["a1"], "1 to 5 minutes": G["a5"] - G["a1"], "5 to 30 minutes": G["a30"] - G["a5"], "inside 30 minutes": G["a30"], "over 30 minutes": DD - G["a30"], "big trades, whole": Bt, "big trades inside a minute": b0("b1"), "big trades inside 5 minutes": b0("b5"), "big trades inside 30 minutes": b0("b30"), "small trades inside 30 minutes": G["a30"] - b0("b30"), "pull: vwap over last": np.log(G["vw"] / G["last"])}.items(): show(lab, cl(x), U)
    print("std bp", {k: round(float(np.nanstd(x[U]) * 1e4), 2) for k, x in {"whole": DD, "minute": G["a1"], "5": G["a5"], "30": G["a30"]}.items()})
    for a, b in ((2005, 2007), (2008, 2009), (2010, 2012)):
        W = U & ((yr >= a) & (yr <= b))[:, None]
        if W.sum() > 20000: show(f"inside 30 minutes, {a}-{b}", cl(G["a30"]), W); show(f"inside a minute, {a}-{b}", cl(G["a1"]), W)
