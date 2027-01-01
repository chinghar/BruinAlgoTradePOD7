"""Shape of the effect: heavy-driven against light-driven moves, block length (ten-minute data of 2012), and the response by size of the step between the clocks."""
from sync import *
def feat3(f, fo):
    d = rd(f); d = d.rename(columns={"vw": "pv"}) if fo == "spec" else d
    if fo == "spec": d["a"] = d.n * d.p; d = d.groupby(["permno", "b"])[["n", "v", "a"]].sum().reset_index()
    else: d["a"] = d.n * d.p
    d = d[(d.n > 0) & (d.v > 0) & (d.a > 0)]; o = None
    for q in ((1, 2, 3, 6) if fo == "bins" else (1,)):
        e = d if q == 1 else d.assign(b=d.b // q).groupby(["permno", "b"])[["n", "v", "a"]].sum().reset_index(); bs = np.sort(e.b.unique()); B = len(bs); pid = np.sort(d.permno.unique()); J, K = np.searchsorted(pid, e.permno), np.searchsorted(bs, e.b); m = lambda c: (lambda a: (a.__setitem__((J, K), e[c].to_numpy(float)), a)[1])(np.zeros((len(pid), B))); n, v, a = m("n"), m("v"), m("a"); lp = np.where(n > 0, np.log(np.where(n > 0, a / np.maximum(n, 1), 1)), np.nan)
        for b in range(1, B): lp[:, b] = np.where(np.isfinite(lp[:, b]), lp[:, b], lp[:, b - 1])
        for b in range(B - 2, -1, -1): lp[:, b] = np.where(np.isfinite(lp[:, b]), lp[:, b], lp[:, b + 1])
        r = np.diff(lp, axis=1); en, ev = n / n.sum(1, keepdims=True), v / v.sum(1, keepdims=True); ad = lambda x: .5 * (x[:, :-1] + x[:, 1:]); x = (ev - en) * B; w = ad(np.abs(x)); o = {"permno": pid, "day": r.sum(1), "fill": (n > 0).mean(1)} if o is None else o; o[f"abs{q}"] = (r * w).sum(1); o[f"heavy{q}"], o[f"light{q}"] = (r * ad(np.maximum(x, 0))).sum(1), (r * ad(np.maximum(-x, 0))).sum(1)
        if q == (3 if fo == "bins" else 1):
            for z, (lo, hi) in enumerate(((0, .1), (.1, .2), (.2, .35), (.35, .6), (.6, 1.), (1., 99))): o[f"s{z}"] = (r * ((w >= lo) & (w < hi))).sum(1)
    return pd.DataFrame(o).assign(date=pd.Timestamp(f.stem), src=fo)
if __name__ == "__main__":
    J = [(f, fo) for fo in ("bins", "spec") for f in sorted(pathlib.Path(f"data/v2/raw/{fo}").glob("*.parquet"))]
    with ThreadPoolExecutor(4) as e_: d = pd.concat(e_.map(lambda a: feat3(*a), J), ignore_index=True).drop_duplicates(["date", "permno"])
    G = {c: put(d, c) for c in d.columns if c not in ("permno", "date", "src")}; isb = put(d.assign(z=(d.src == "bins") * 1.), "z"); U0 = ok & np.isfinite(G["day"]) & np.isfinite(sd) & (G["fill"] > .8); U12 = U0 & (isb == 1)
    for h in (1, 5, 10):
        run(G, ("heavy1", "light1", "day"), U0, hs=(h,), lab="all"); C = {k: clip(G[k], U0) for k in [f"s{z}" for z in range(6)]}; w, s = multi(list(C.values()), 1, h, U0, max(1, h // 4 + 1)); print(f"   d{h} response to a move by size of the step between clocks (0-.1,.1-.2,.2-.35,.35-.6,.6-1,1+): " + "  ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(w, s)), flush=True)
    for q in (1, 2, 3, 6): run(G, (f"abs{q}", "day"), U12, hs=(1, 5), lab=f"{q}0min")
