"""Does the give-back tilt forecast? Tilt = mean improvement given to public sellers minus that given to public buyers (cents), against the known retail imbalance. Wider universe, 2010-2012 days pulled so far."""
from w3 import *
F = [f for f in sorted(pathlib.Path("data/v2/raw/demon").glob("*.parquet")) if f.stat().st_size > 500]
with ThreadPoolExecutor(4) as e_: d = pd.concat(e_.map(rd, F), ignore_index=True)
d["i"], d["j"] = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); d = d[(d.i >= 0) & (d.j >= 0)]; days = np.unique(d.i); A = {}
for l, tag in ((0, "c"), (None, "f")):
    for c in range(4):
        q = d[(d.c == c) & ((d.l == 0) if l == 0 else True)]
        for k in ("n", "v", "z", "zv"): a = np.zeros((T, N)); np.add.at(a, (q.i.to_numpy(), q.j.to_numpy()), q[k].to_numpy(float)); A[f"{k}{c}{tag}"] = a
if __name__ == "__main__":
    for tag, lab in (("c", "to 15:40"), ("f", "to 16:00")):
        ns, nb, zs, zb, vs, vb, zvs, zvb = (A[f"{k}{c}{tag}"] for k, c in (("n", 1), ("n", 2), ("z", 1), ("z", 2), ("v", 1), ("v", 2), ("zv", 1), ("zv", 2))); zb, zvb = nb - zb, vb - zvb; U = ok & (ns >= 20) & (nb >= 20); ms, mb = zs / np.maximum(ns, 1), zb / np.maximum(nb, 1); mvs, mvb = zvs / np.maximum(vs, 1), zvb / np.maximum(vb, 1); print(lab, "days", len(days), "stock-days", int(U.sum()), "mean give-back sell, buy", ms[U].mean().round(4), mb[U].mean().round(4), "std of tilt", (ms - mb)[U].std().round(4))
        X = {"tilt (trades)": ms - mb, "tilt (shares)": mvs - mvb, "log ratio": np.log((ms + .002) / (mb + .002)), "imbalance, trades": (nb - ns) / np.maximum(nb + ns, 1), "imbalance, shares": (vb - vs) / np.maximum(vb + vs, 1), "total given (signed)": (zs - zb) / np.maximum(ns + nb, 1), "total given, shares": (zvs - zvb) / np.maximum(vs + vb, 1), "midpoint share": A["v3" + tag] / np.maximum(sum(A[f"v{c}{tag}"] for c in range(4)), 1)}
        for k, x in X.items():
            y = np.where(U, x, np.nan); y = y - np.nanmean(y, 1, keepdims=True); y = np.nan_to_num(y / np.nanstd(y)); y = np.clip(y, -4, 4) * U; print(f"   {k:24s}", "  ".join((lambda w, s: "d%d-%d %6.2f (t %5.1f)" % (a, b, w[0] * 100, w[0] / s[0]))(*multi([y], a, b, U, max(1, b // 3 + 1))) for a, b in ((1, 1), (2, 5), (6, 10), (1, 5), (1, 10))), flush=True)
