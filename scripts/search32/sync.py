"""Two clocks: F_v(s) = share of the day's shares traded by time s, F_n(s) = share of the day's trades. Which weighting of the day's moves tells continuation from reversal? Per-file features, both old pulls (ten-minute blocks in 2012, coarser blocks 2005-2008)."""
from w3 import *
OUT = pathlib.Path(__file__).parent / "sync.parquet"
def feat(f, fo):
    d = rd(f); d = d.rename(columns={"vw": "pv"}) if fo == "spec" else d
    if fo == "spec": d["a"], d["w"] = d.n * d.p, d.v * d.pv; d = d.groupby(["permno", "b"])[["n", "v", "a", "w"]].sum().reset_index(); d["p"], d["pv"] = d.a / d.n, d.w / d.v
    d = d[(d.n > 0) & (d.v > 0) & (d.p > 0)]; bs = np.sort(d.b.unique()); B = len(bs); pid = np.sort(d.permno.unique()); J = np.searchsorted(pid, d.permno); K = np.searchsorted(bs, d.b); m = lambda c: (lambda a: (a.__setitem__((J, K), d[c].to_numpy(float)), a)[1])(np.zeros((len(pid), B)))
    n, v, p, w = m("n"), m("v"), m("p"), m("pv"); lp = np.where(p > 0, np.log(np.where(p > 0, p, 1)), np.nan)
    for b in range(1, B): lp[:, b] = np.where(np.isfinite(lp[:, b]), lp[:, b], lp[:, b - 1])
    for b in range(B - 2, -1, -1): lp[:, b] = np.where(np.isfinite(lp[:, b]), lp[:, b], lp[:, b + 1])
    r = np.diff(lp, axis=1); Nn, Vv = n.sum(1, keepdims=True), v.sum(1, keepdims=True); en, ev = n / Nn, v / Vv; g = (np.cumsum(ev, 1) - np.cumsum(en, 1))[:, :-1]; ad = lambda x: .5 * (x[:, :-1] + x[:, 1:]); ls = np.log(np.where(n > 0, v / np.maximum(n, 1), Vv / Nn) / (Vv / Nn)); big = (n.sum(1) >= 100) & ((n > 0).mean(1) > .8); prof = np.abs(g[big]).mean(0) if big.any() else 0
    o = {"day": r.sum(1), "arm": (r * g).sum(1), "r|g|": (r * np.abs(g)).sum(1), "r g2": (r * g * g).sum(1), "push": (r * np.maximum(g, 0)).sum(1), "catch": (r * np.minimum(g, 0)).sum(1), "prof": (r * prof).sum(1), "r|dg|": (r * ad(np.abs(ev - en))).sum(1) * B, "r dg": (r * ad(ev - en)).sum(1) * B, "r size": (r * ad(ls)).sum(1), "r |size|": (r * ad(np.abs(ls))).sum(1), "r vol": (r * ad(ev)).sum(1) * B, "r cnt": (r * ad(en)).sum(1) * B, "ins": np.where((n > 0) & (v > 0), v * np.log(np.where((p > 0) & (w > 0), p / np.where(w > 0, w, 1), 1)), 0).sum(1) / Vv[:, 0], "clump": np.abs(g).mean(1), "n": Nn[:, 0], "v": Vv[:, 0], "fill": (n > 0).mean(1), "path": np.abs(r).sum(1)}
    return pd.DataFrame({"permno": pid, **o}).assign(date=pd.Timestamp(f.stem), src=fo, B=B)
def table():
    if OUT.exists(): return pd.read_parquet(OUT)
    J = [(f, fo) for fo in ("bins", "spec") for f in sorted(pathlib.Path(f"data/v2/raw/{fo}").glob("*.parquet"))]
    with ThreadPoolExecutor(4) as e_: d = pd.concat(e_.map(lambda a: feat(*a), J), ignore_index=True)
    d = d.drop_duplicates(["date", "permno"]); d.to_parquet(OUT); return d
def put(d, c): a = np.full((T, N), np.nan); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); k = (i >= 0) & (j >= 0); a[i[k], j[k]] = d[c].to_numpy(float)[k]; return a
def run(G, ks, U, hs=(1, 5, 10), lab=""):
    C = {k: clip(G[k], U) for k in ks}
    for h in hs: w, s = multi(list(C.values()), 1, h, U, max(1, h // 4 + 1)); print(f"{lab:5s}d{h:2d} " + "  ".join(f"{k} {a:.2f} (t {a / b:.1f}, {a * C[k][U].std() * 100:.2f})" for k, a, b in zip(C, w, s)), flush=True)
if __name__ == "__main__":
    d = table(); print(d.groupby("src").agg(days=("date", "nunique"), rows=("permno", "size"), B=("B", "median"))); G = {c: put(d, c) for c in d.columns if c not in ("permno", "date", "src", "B")}; isb = put(d.assign(z=(d.src == "bins") * 1.), "z"); U0 = ok & np.isfinite(G["day"]) & np.isfinite(sd) & (G["fill"] > .8)
    for lab, U in (("all", U0), ("2012", U0 & (isb == 1)), ("05-08", U0 & (isb == 0))):
        print(lab, "stock-days", int(U.sum()), "days", int(U.any(1).sum())); run(G, ("push", "catch", "day", "ins"), U, lab=lab); run(G, ("r|g|", "day", "ins"), U, lab=lab); run(G, ("r|g|", "prof", "day", "ins"), U, lab=lab)
    print("which weighting (each with the day's move)"); [run(G, (k, "day"), U0, lab=k[:5]) for k in ("r|g|", "r g2", "r|dg|", "r dg", "r size", "r |size|", "r vol", "r cnt")]; run(G, ("r|g|", "r|dg|", "r |size|", "r vol", "r cnt", "day"), U0, lab="all")
