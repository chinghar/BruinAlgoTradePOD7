"""Per stock-day features of the two clocks from data/v2/raw/sound, cached by day. c = trades to 15:40 (blocks 0-36), f = to 16:00. Blocks of 60, 30 and 10 minutes, anchored at the end so that the first block is the short one."""
import sys, pathlib; import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
IN, OUT = pathlib.Path("data/v2/raw/sound"), pathlib.Path("data/v2/raw/sfeat"); EDGE = (0, .1, .2, .35, .6, 1., 99)
def cubes(d, last, q):
    """Arrays stock x block of trades, shares and dollar sums; q ten-minute blocks are joined, counted back from the last one."""
    d = d[d.b <= last]; k = (d.b.to_numpy(int) + (q - 1 - last % q)) // q; B = (last + (q - 1 - last % q)) // q + 1; pid, J = np.unique(d.sym.to_numpy(), return_inverse=True); M = np.zeros((4, len(pid), B)); n, v = d.n.to_numpy(float), d.v.to_numpy(float)
    for i, x in enumerate((n, v, n * d.p.to_numpy(float), v * d.vw.to_numpy(float))): np.add.at(M[i], (J, k), x)
    return pid, M
def fill(x):
    for b in range(1, x.shape[1]): x[:, b] = np.where(np.isfinite(x[:, b]), x[:, b], x[:, b - 1])
    for b in range(x.shape[1] - 2, -1, -1): x[:, b] = np.where(np.isfinite(x[:, b]), x[:, b], x[:, b + 1])
    return x
def one(f):
    o = OUT / f.name
    if o.exists(): return 0
    d = pd.read_parquet(f); R = {}
    for tag, last in (("c", 36), ("f", 38)):
        for q in (6, 3, 1):
            pid, (n, v, a, w) = cubes(d, last, q); B = n.shape[1]; has = n > 0; lp = fill(np.where(has, np.log(np.where(has, a / np.maximum(n, 1), 1)), np.nan)); r = np.diff(lp, axis=1); en, ev = n / n.sum(1, keepdims=True), v / v.sum(1, keepdims=True); x = (ev - en) * B; ad = lambda y: .5 * (y[:, :-1] + y[:, 1:]); c = ad(np.abs(x)); t = f"{tag}{q * 10}"; z = {}
            z["day"] = r.sum(1); z["rw"] = (r * c).sum(1); z["rw2"] = (r * c * c).sum(1); z["heavy"], z["light"] = (r * ad(np.maximum(x, 0))).sum(1), (r * ad(np.maximum(-x, 0))).sum(1); ls = np.log(np.where(has, (v / np.maximum(n, 1)) / (v.sum(1) / n.sum(1))[:, None], 1)); z["rs"], z["ras"] = (r * ad(ls)).sum(1), (r * ad(np.abs(ls))).sum(1); z["arm"] = ((en - ev) * lp).sum(1); z["clump"] = np.abs(x).mean(1)
            if q == 6: z.update({f"s{i}": (r * ((c >= lo) & (c < hi))).sum(1) for i, (lo, hi) in enumerate(zip(EDGE[:-1], EDGE[1:]))})
            if q == 1: z["ins"] = np.where(has & (v > 0), v * np.log(np.where(has & (v > 0), (a / np.maximum(n, 1)) / np.where(v > 0, w / np.maximum(v, 1), 1), 1)), 0).sum(1) / v.sum(1); z["fill"] = has.mean(1); z["first"], z["last"] = np.exp(lp[:, 0]), np.exp(lp[:, -1]); z["n"], z["v"], z["dv"] = n.sum(1), v.sum(1), w.sum(1)
            R.update({f"{k}_{t}": pd.Series(y, pid, dtype="float32") for k, y in z.items()})
    pd.DataFrame(R).rename_axis("sym").reset_index().to_parquet(o, index=False, compression="zstd"); return 1
def build(workers=3):
    OUT.mkdir(exist_ok=True); F = [f for f in sorted(IN.glob("*.parquet")) if not (OUT / f.name).exists() and f.stat().st_size > 1000]
    with ProcessPoolExecutor(workers) as ex: return sum(ex.map(one, F, chunksize=8))
if __name__ == "__main__": print("new days", build())
