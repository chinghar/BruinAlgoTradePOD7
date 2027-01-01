"""Load the two-clock features into day x stock grids of the wide universe."""
from w3 import *
import sfeat
def load(cols):
    F = sorted(sfeat.OUT.glob("*.parquet")); use = ["sym", *cols]
    def rr(f): d = pd.read_parquet(f, columns=use); day = pd.Timestamp(f.stem); m = NM[(NM.namedt <= day) & (NM.nameendt >= day)].drop_duplicates("ticker", keep=False).set_index("ticker").permno; d["j"] = ids.get_indexer(d.sym.map(m).fillna(-1).astype(int)); d["i"] = D.get_indexer([day])[0]; return d[(d.j >= 0) & (d.i >= 0)].drop(columns="sym")
    with ThreadPoolExecutor(4) as e_: d = pd.concat(e_.map(rr, F), ignore_index=True)
    d = d.drop_duplicates(["i", "j"]); G = {}
    for c in cols: a = np.full((T, N), np.nan, dtype="float32"); a[d.i, d.j] = d[c].to_numpy("float32"); G[c] = a
    return G, np.unique(d.i)
def show(G, ks, U, hs=(1, 5, 10), lab="", dens=None):
    C = {k: clip(G[k], U) for k in ks}; nd = int(U.any(1).sum()); dens = dens or nd / max(1, np.ptp(np.flatnonzero(U.any(1))) + 1)
    for h in hs: w, s = multi(list(C.values()), 1, h, U, max(1, int(h * dens) + 2)); print(f"{lab:6s}d{h:2d} " + "  ".join(f"{k} {a:.3f} (t {a / b:.1f}, {a * C[k][U].std() * 100:.2f})" for k, a, b in zip(C, w, s)), flush=True)
