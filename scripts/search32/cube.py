"""Day x stock x block cubes of the wide universe from data/v2/raw/sound: trades n, shares v, sum of prices a. Fourteen blocks: 0 = 9:30-9:40, 1-12 = half-hours to 15:40, 13 = 15:40-16:00. Only new days are read."""
from w3 import *
C0 = pathlib.Path("data/v2/raw/cube"); C0.mkdir(exist_ok=True); B30 = 14; BL = np.array([0] + [1 + (b - 1) // 3 for b in range(1, 37)] + [13, 13]); IN = pathlib.Path("data/v2/raw/sound")
def build():
    M = {c: (np.lib.format.open_memmap(C0 / f"{c}.npy", "r+") if (C0 / f"{c}.npy").exists() else np.lib.format.open_memmap(C0 / f"{c}.npy", "w+", "float32", (T, N, B30))) for c in "nva"}; have = set(np.flatnonzero(M["n"].reshape(T, -1).any(1))); F = [f for f in sorted(IN.glob("*.parquet")) if f.stat().st_size > 1000 and D.get_indexer([pd.Timestamp(f.stem)])[0] not in have]
    def rr(f): d = pd.read_parquet(f); day = pd.Timestamp(f.stem); i = D.get_indexer([day])[0]; m = NM[(NM.namedt <= day) & (NM.nameendt >= day)].drop_duplicates("ticker", keep=False).set_index("ticker").permno; u, inv = np.unique(d.sym.to_numpy(), return_inverse=True); j = ids.get_indexer(pd.Series(u).map(m).fillna(-1).astype(int))[inv]; k = (j >= 0) & d.b.between(0, 38).to_numpy(); return i, j[k], BL[d.b.to_numpy(int)[k]], d.n.to_numpy(float)[k], d.v.to_numpy(float)[k], d.p.to_numpy(float)[k]
    with ThreadPoolExecutor(3) as e_:
        for i, j, b, n, v, p in e_.map(rr, F):
            if i < 0: continue
            for c, x in (("n", n), ("v", v), ("a", n * p)): z = np.zeros((N, B30), "float32"); np.add.at(z, (j, b), x); M[c][i] = z
    for c in M: M[c].flush()
    return len(F)
def get(): return {c: np.load(C0 / f"{c}.npy", mmap_mode="r") for c in "nva"}
def join(X, q, last=12):
    """Blocks up to `last` joined q at a time (half-hours), the first ten minutes kept apart; q=2 gives hours."""
    i = [0] + [1 + (b - 1) // q for b in range(1, last + 1)]; B = max(i) + 1; o = np.zeros((*X.shape[:2], B), "float32")
    for b, k in enumerate(i): o[:, :, k] += X[:, :, b]
    return o
def moves(M, days, q=2, last=12):
    """Per day and stock: move r between neighbouring blocks, step x (share of shares minus share of trades, times the number of blocks) of each block, filled?"""
    n, v, a = (join(np.asarray(M[c][days]), q, last) for c in "nva"); has = n > 0; lp = np.where(has, np.log(np.where(has, a / np.maximum(n, 1), 1)), np.nan); B = n.shape[2]
    for b in range(1, B): lp[:, :, b] = np.where(np.isfinite(lp[:, :, b]), lp[:, :, b], lp[:, :, b - 1])
    for b in range(B - 2, -1, -1): lp[:, :, b] = np.where(np.isfinite(lp[:, :, b]), lp[:, :, b], lp[:, :, b + 1])
    N_, V_ = n.sum(2, keepdims=True), v.sum(2, keepdims=True); x = (v / np.maximum(V_, 1) - n / np.maximum(N_, 1)) * B; return np.diff(lp, axis=2), x, n, v, lp, has.all(2)
if __name__ == "__main__": print("new", build())
