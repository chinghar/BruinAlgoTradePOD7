"""Lock-in test: does the price push across the minute mark forecast later returns, and do the control marks not? Days pulled so far."""
from dpan import *
def lock():
    F = [f for f in sorted(pathlib.Path("data/v2/raw/lock").glob("*.parquet")) if f.stat().st_size > 500]
    with ThreadPoolExecutor(4) as ex: d = pd.concat(ex.map(rd, F), ignore_index=True)
    d["i"], d["j"] = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); return d[(d.i >= 0) & (d.j >= 0)].drop_duplicates(["i", "j", "o"])
if __name__ == "__main__":
    d = lock(); days = np.sort(np.unique(d.i)); print("days", len(days), D[days[0]].date(), D[days[-1]].date()); G = {}
    for o in (0, 13, 30, 47):
        s = d[d.o == o]
        for c in ("r", "r2", "sv", "v1", "v0", "nm"): a = np.full((T, N), np.nan); a[s.i, s.j] = s[c].to_numpy(float); G[c, o] = a
    U = ok & np.isfinite(G["r", 0]) & np.isfinite(G["r", 13]) & np.isfinite(G["r", 47]) & (G["nm", 0] >= 5); print("stock-days", int(U.sum()), "median minutes", np.median(G["nm", 0][U]))
    H = ((1, 1), (2, 5), (6, 10), (2, 10)); show = lambda lab, x, V=U: print(f"{lab:38s}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(z(x, U=V), a, b, V)) for a, b in H), flush=True)
    for o in (0, 13, 30, 47): show(f"push at :{o:02d}", G["r", o] / sd)
    for o in (0, 13, 30, 47): show(f"push at :{o:02d}, per own noise", G["r", o] / np.sqrt(G["r2", o] + 1e-12))
    for o in (0, 13, 30, 47): show(f"signed dollars at :{o:02d}, share", G["sv", o] / (G["v1", o] + G["v0", o]))
    df = G["r", 0] / np.sqrt(G["r2", 0] + 1e-12) - .5 * (G["r", 13] / np.sqrt(G["r2", 13] + 1e-12) + G["r", 47] / np.sqrt(G["r2", 47] + 1e-12)); show("LOCK-IN difference, per own noise", df); show("LOCK-IN difference, price units", (G["r", 0] - .5 * (G["r", 13] + G["r", 47])) / sd)
    ds = G["sv", 0] / (G["v1", 0] + G["v0", 0]) - .5 * (G["sv", 13] / (G["v1", 13] + G["v0", 13]) + G["sv", 47] / (G["v1", 47] + G["v0", 47])); show("LOCK-IN difference, signed share", ds); pw = np.log(G["v1", 0] / G["v0", 0]) - .5 * (np.log(G["v1", 13] / G["v0", 13]) + np.log(G["v1", 47] / G["v0", 47])); show("clock power (volume jump)", pw)
    dense = U & (G["nm", 0] >= 40); show("LOCK-IN, 40+ minutes", df, dense); show("push at :00, 40+ minutes", G["r", 0] / np.sqrt(G["r2", 0] + 1e-12), dense); cr = lambda a, b: round(float(np.corrcoef(np.nan_to_num(a[U]), np.nan_to_num(b[U]))[0, 1]), 3); day_ = dd / sd; print("correlation with the same day's open-to-close return:", {o: cr(np.clip(G['r', o] / sd, -3, 3), np.clip(day_, -5, 5)) for o in (0, 13, 30, 47)})
