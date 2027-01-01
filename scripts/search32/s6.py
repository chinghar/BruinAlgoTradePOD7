"""Is the clock distance only block trades? Size-class data (159 days, 2005-2008): the distance with the big classes left out, and between pairs of size-class clocks."""
from sync import *
def feat6(f):
    d = rd(f); d = d[(d.n > 0) & (d.v > 0)]; bs = np.sort(d.b.unique()); B = len(bs); pid = np.sort(d.permno.unique()); J, K, C_ = np.searchsorted(pid, d.permno), np.searchsorted(bs, d.b), d.c.to_numpy(int); Q = C_.max() + 1; n, v, a = (np.zeros((len(pid), B, Q)) for _ in range(3)); np.add.at(n, (J, K, C_), d.n.to_numpy(float)); np.add.at(v, (J, K, C_), d.v.to_numpy(float)); np.add.at(a, (J, K, C_), (d.n * d.p).to_numpy(float)); nt = n.sum(2); lp = np.where(nt > 0, np.log(np.where(nt > 0, a.sum(2) / np.maximum(nt, 1), 1)), np.nan)
    for b in range(1, B): lp[:, b] = np.where(np.isfinite(lp[:, b]), lp[:, b], lp[:, b - 1])
    for b in range(B - 2, -1, -1): lp[:, b] = np.where(np.isfinite(lp[:, b]), lp[:, b], lp[:, b + 1])
    sh = lambda y: y / np.maximum(y.sum(1, keepdims=True), 1e-9); dist = lambda p, q: np.abs(sh(p) - sh(q)).sum(1); o = {"permno": pid, "day": lp[:, -1] - lp[:, 0], "fill": (nt > 0).mean(1), "all": dist(v.sum(2), nt)}
    for k in range(Q - 1, 1, -1): o[f"below{k}"] = dist(v[:, :, :k].sum(2), n[:, :, :k].sum(2))
    o["small_mid"], o["small_big"], o["mid_big"] = dist(n[:, :, 0], n[:, :, 1:3].sum(2)), dist(n[:, :, 0], n[:, :, 3:].sum(2)), dist(n[:, :, 1:3].sum(2), n[:, :, 3:].sum(2)); o["bigshare"] = v[:, :, 3:].sum((1, 2)) / v.sum((1, 2)); return pd.DataFrame(o).assign(date=pd.Timestamp(f.stem)), pd.Series(n.sum((0, 1)) / n.sum()).round(3).to_dict(), B
if __name__ == "__main__":
    F = sorted(pathlib.Path("data/v2/raw/spec").glob("*.parquet"))
    with ThreadPoolExecutor(4) as e_: z = list(e_.map(feat6, F))
    print("share of trades by class", z[80][1], "blocks", z[80][2]); d = pd.concat([a for a, _, _ in z], ignore_index=True).drop_duplicates(["date", "permno"]); G = {c: put(d, c) for c in d.columns if c not in ("permno", "date")}; U = ok & np.isfinite(G["day"]) & np.isfinite(sd) & (G["fill"] > .9); print("stock-days", int(U.sum())); day = G["day"]; X = {k: day * np.nan_to_num(G[k]) for k in G if k not in ("day", "fill")}; X["day"] = day
    for k in X:
        if k != "day": run(X, (k, "day"), U, hs=(1, 5), lab="")
    print("joint"); run(X, ("all", "small_mid", "small_big", "mid_big", "bigshare", "day"), U, hs=(1, 5)); run(X, ("all", "below3", "day"), U, hs=(1, 5))
