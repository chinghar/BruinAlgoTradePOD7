"""Closing law by time scale on the wider universe, trades cut at 15:40 (326 days of the time-scale pull, 2005-2010)."""
from wide import *
import pathlib
from concurrent.futures import ThreadPoolExecutor
NM = pd.read_parquet(pathlib.Path(__file__).parent / "names.parquet")
def rd(f): d = pd.read_parquet(f); day = pd.Timestamp(f.stem); m = NM[(NM.namedt <= day) & (NM.nameendt >= day)].drop_duplicates("ticker", keep=False).set_index("ticker").permno; d["permno"] = d.sym.map(m); d = d.dropna(subset=["permno"]); d["date"] = day; return d.drop(columns="sym")
def grid(folder, cols):
    F = [f for f in sorted(pathlib.Path(f"data/v2/raw/{folder}").glob("*.parquet")) if f.stat().st_size > 500]
    with ThreadPoolExecutor(4) as e_: d = pd.concat(e_.map(rd, F), ignore_index=True)
    d["i"], d["j"] = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); d = d[(d.i >= 0) & (d.j >= 0)].drop_duplicates(["i", "j"]); G = {}
    for c in cols: a = np.full((T, N), np.nan); a[d.i, d.j] = d[c].to_numpy(float); G[c] = a
    return G, np.unique(d.i)
def clip(x, W): y = np.where(W & np.isfinite(x), x / sd, 0); return np.clip(y, *np.percentile(y[W], [.5, 99.5])) * W
def multi(xs, a, b, v0, L):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = v0.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); Q = [np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0) for x in xs]; M = np.array([[(p * q).sum() for q in Q] for p in Q]); w = np.linalg.solve(M, np.array([(p * Yy).sum() for p in Q])); e = np.where(v, Yy - sum(c * q for c, q in zip(w, Q)), 0); Sg = np.stack([(q * e).sum(1) for q in Q], 1); Sg = Sg[v.any(1)]; O_ = Sg.T @ Sg + sum((1 - h / (L + 1)) * (Sg[h:].T @ Sg[:-h] + Sg[:-h].T @ Sg[h:]) for h in range(1, L + 1)); Mi = np.linalg.inv(M); return w, np.sqrt(np.diag(Mi @ O_ @ Mi))
if __name__ == "__main__":
    G, days = grid("scal", ("p", "vw", "a1", "a5", "a30", "last")); DD = np.log(G["p"] / G["vw"]); U = ok & np.isfinite(DD) & np.isfinite(V["D3"]) & np.isfinite(G["last"]) & (G["last"] > 0); print("days", len(days), "stock-days", int(U.sum()))
    X = {"daily file to 16:00": V["D3"], "arm to 15:40": DD, "inside a minute": G["a1"], "1-5 min": G["a5"] - G["a1"], "5-30 min": G["a30"] - G["a5"], "over 30 min": DD - G["a30"], "pull (mass over last)": np.log(G["vw"] / G["last"])}; C = {k: clip(x, U) for k, x in X.items()}
    for k, x in C.items(): print(f"{k:24s} std {x[U].std():.4f}", "  ".join((lambda w, s: "to d%d %6.3f±%.3f (%5.2f, t %4.1f)" % (h, w[0], s[0], w[0] * x[U].std() * 100, w[0] / s[0]))(*multi([x], 1, h, U, max(1, h // 5 + 1))) for h in (1, 5, 10)), flush=True)
    for h in (1, 5, 10): w, s = multi([C[k] for k in ("inside a minute", "1-5 min", "5-30 min", "over 30 min", "pull (mass over last)")], 1, h, U, max(1, h // 5 + 1)); print(f"together, to day {h}: " + "  ".join(f"{k} {a:.2f}±{b:.2f}" for k, a, b in zip(("minute", "1-5", "5-30", "over 30", "pull"), w, s)))
