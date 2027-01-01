"""Workbench: tradable version. Night orders (close) use today's price path and yesterday's trade cloud; day orders (open) use the whole of today's cloud. Peer gaps and the force law as states. 2004-2012."""
import numpy as np, pandas as pd, sys, time, gc, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from netspec.edge import engine as g, bt
HERE = Path(__file__).parent; O = HERE / "mp"
def neighbours(P, k=10):
    D, ok = P["days"], P["ok"].to_numpy(); r = ((1 + P["night"]) * (1 + P["day"]) - 1); E = r.sub(r.where(P["ok"]).mean(axis=1), axis=0).clip(-.15, .15).fillna(0).to_numpy(); st = np.flatnonzero(np.r_[True, D.month[1:] != D.month[:-1]]); out = []
    for a, b in zip(st, np.r_[st[1:], len(D)]):
        c = np.flatnonzero(ok[max(a - 21, 0):b].any(0))
        if a < 120 or len(c) < 50: continue
        e = E[max(a - 250, 0):a][:, c]; e = (e - e.mean(0)) / np.maximum(e.std(0), 1e-9); K = e.T @ e; np.fill_diagonal(K, -np.inf); out.append((a, b, c, np.argpartition(-K, k, axis=1)[:, :k]))
    return out
def gap(Z, NB, ok):
    G = np.zeros_like(Z)
    for a, b, c, n in NB: z = np.where(ok[a:b][:, c], Z[a:b][:, c], np.nan); m = np.nanmean(z[:, n], -1); G[a:b, c] = np.nan_to_num(z - m)
    return G
def build():
    P = g.load(2004, 2012); ok = P["ok"].to_numpy(); X, _ = g.states(P); Z = np.load(O / "X.npy", mmap_mode="r"); nm = pd.read_csv(O / "names.csv", header=None)[0].tolist(); NB = neighbours(P); F = {f"long {i}": X[:, :, i] for i in range(8)}
    for n in nm: F[n] = np.asarray(Z[:, :, nm.index(n)])
    for n in ("night", "morning", "afternoon", "last place", "range place", "flow", "mass dipole", "charge retail", "charge count", "charge 50k"): F["gap " + n] = gap(F[n], NB, ok)
    for n in ("long 0", "long 1", "long 4", "long 5"): F["gap " + n] = gap(F[n], NB, ok)
    # torque: mark-to-market result of each class today, and centre gap big against rest
    names = list(F); A = np.stack([F[n] for n in names], -1).astype("float32"); np.save(O / "L.npy", A); pd.Series(names).to_csv(O / "lnames.csv", index=False, header=False); print("states", A.shape)
LONG = [f"long {i}" for i in range(8)]; PATH = ["night", "morning", "afternoon"]; CL = ["last place", "range place", "flow", "open", "noon", "high", "low", "spread of cloud", "before open", "book tilt"]; CH = ["charge retail", "charge 20k", "charge 50k", "charge count", "charge tick"]; CE = ["mass dipole", "buys count", "buys mass", "sells count", "sells mass", "buys 20k", "sells 20k", "buys 50k", "sells 50k", "buys retail", "sells retail"]
GP = ["gap night", "gap morning", "gap afternoon", "gap long 0", "gap long 1", "gap long 4", "gap long 5"]; GC = ["gap last place", "gap range place", "gap flow", "gap mass dipole", "gap charge retail", "gap charge count", "gap charge 50k"]; y = lambda L: [(n, 1) for n in L]; t = lambda L: [(n, 0) for n in L]
SETS = {  # leg night: known at 15:45 (path of quotes today, cloud of yesterday); leg day: known after the close
 "a base": (t(LONG + PATH), t(LONG + PATH + ["last place", "range place"])),
 "b base + peers": (t(LONG + PATH + GP), t(LONG + PATH + ["last place", "range place"] + GP + ["gap last place", "gap range place"])),
 "c base + flows": (t(LONG + PATH) + y(CH + ["flow"]), t(LONG + PATH + ["last place", "range place", "flow"] + CH)),
 "d base + peers + flows": (t(LONG + PATH + GP) + y(CH + ["flow"]), t(LONG + PATH + ["last place", "range place", "flow"] + CH + GP + ["gap last place", "gap range place"])),
 "e + centres": (t(LONG + PATH + GP) + y(CH + CL + CE), t(LONG + PATH + CL + CH + CE + GP + ["gap last place", "gap range place"])),
 "f + centres + their gaps": (t(LONG + PATH + GP) + y(CH + CL + CE + GC), t(LONG + PATH + CL + CH + CE + GP + GC))}
def fit(sets):
    P = g.load(2004, 2012); _, S_ = g.states(P); A = np.load(O / "L.npy", mmap_mode="r"); nm = pd.read_csv(O / "lnames.csv", header=None)[0].tolist(); yr = P["days"].year.to_numpy()
    for lab, legs in sets.items():
        line = [lab]
        for h, use in zip(("night", "day"), legs):
            V = np.empty(A.shape[:2] + (len(use),), "float32")
            for q, (n, lag) in enumerate(use): z = A[:, :, nm.index(n)]; V[:, :, q] = z if lag == 0 else np.concatenate([np.zeros_like(z[:1]), z[:-1]])
            Q = dict(P); F, B = g.forecasts(Q, V, S_, 2006, 2012); F = F[h]; np.save(O / f"f_{lab[0]}_{h}.npy", F.astype("float32")); e = P[h].sub(P[h].where(P["ok"]).mean(axis=1), axis=0).shift(-1).to_numpy(); m = np.isfinite(F) & np.isfinite(e); ts = [q for q in range(len(e)) if m[q].sum() > 100]; ic = pd.Series([pd.Series(F[q][m[q]]).rank().corr(pd.Series(e[q][m[q]]).rank()) for q in ts]).groupby(yr[ts]).mean() * 100; line.append(h + " " + " ".join(f"{v:.1f}" for v in ic)); del V; gc.collect()
        print(*line, sep=" | ", flush=True)
def book(a):
    k, y0, y1, bps, plan, risk = a; P = g.load(y0 - 2, y1); _, S_ = g.states(P); P0 = pd.read_pickle(O / "axes.pkl"); F = {h: pd.DataFrame(np.load(O / f"f_{k}_{h}.npy"), P0[0], P0[1]).reindex(index=P["days"], columns=P["ids"]).to_numpy().astype(float) for h in ("night", "day")}; E = g.exposures(P); R = g.factor_returns(P, E)
    return g.backtest(P, F, S_, E, R, P["days"][np.searchsorted(P["days"].year, y0) - 5], f"{y1}-12-31", bps, .005, risk, plan=plan).loc[f"{y0}-01-01":]
def books(keys, plan=(4.0, .01), risk=230.0):
    J = [(k, y, y + 1 if y < 2012 else 2012, 3.0, plan, risk) for k in keys for y in (2006, 2008, 2010, 2012)]
    with ProcessPoolExecutor(5, mp_context=get_context("spawn")) as ex: Q = list(ex.map(book, J))
    for n, k in enumerate(keys):
        o = pd.concat(Q[n * 4:n * 4 + 4]); o.to_csv(O / f"daily_{k}.csv"); s = lambda x: round(bt.sharpe(x, 252), 2); h = o.groupby(o.index.year); m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); print(k, "gross", s(o.gross), "| net at 2bp", s(o.net + o.to * 1e-4), "3bp", s(o.net), "4bp", s(o.net - o.to * 1e-4), "| monthly at 3bp", round(bt.sharpe(m, 12), 2), "| vol", round(o.net.std() * 252 ** .5, 3), "turnover", round(o.to.mean(), 2), "| 3bp by year", {y: s(x.net) for y, x in h}, "| gross bps per $", (h.gross.sum() / h.to.sum() * 1e4).round(1).to_dict(), "| night share", round(o.night.sum() / o.gross.sum(), 2), flush=True)
if __name__ == "__main__":
    t0 = time.time()
    if "build" in sys.argv: build()
    if "fit" in sys.argv: fit(SETS)
    print("sec", round(time.time() - t0), flush=True)
    if "book" in sys.argv: books("abcdef"); print("sec", round(time.time() - t0))
