"""Second version of the auction book. Rules: reports_kick/PREREG2.md. Usage: run2.py sim | design | screen | test | last   (the last three run once each, behind a lock)"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import run as r
from netspec.edge import bt, kick as k

COUNT, USE, OWN = 120, k.NAMES + ("week",), k.OWN
CASES = {"FULL": (USE, {}), "FULL x2": (USE, dict(mult=2.0)), "PLAIN": (OWN, {}), "PLAIN x2": (OWN, dict(mult=2.0)), "FULL 10M": (USE, dict(capital=1e7)), "FULL 250M": (USE, dict(capital=2.5e8))}
ADD = ["gross", "cost", "impact", "to", "lev", "held", "hedge", "net"]


def feed(kind, y1, first, real):
    """Panel and states at 16:00 (for the fit) and at 15:59:50 (for trading), real or imitated."""
    F, D, ids = k.load(2004, y1, kind); P = k.panel(F, D, ids); S = k.states(P, {**k.peers(P), **k.week(P)})
    if real:
        F2, got = k.anchored(F, D, ids, kind); want = D[(D.year >= first) & ~k.half_days(D)]; print(kind, "days with 15:59:50 quotes", len(got.intersection(want)), "of", len(want), flush=True)
    else:
        F2 = r.jitter(F, P, D, ids, 0 if kind == "stocks" else 7, kind)
    P2 = k.panel(F2, D, ids); return P, S, P2, k.states(P2, {**k.peers(P2), **k.week(P2)}, P, k.NOISE)


def books(a):
    """All books of one group of securities. Coefficients always come from the stocks."""
    kind, y1, first, real, B, cases = a; P, S, P2, S2 = feed(kind, y1, first, real); M = r.spy(2003, y1); be, h, years = k.betas(P, M), k.temperature(P), range(first, y1 + 1)
    B = B or {use: k.fit(P, S, use, years) for use in (USE, OWN)}; print(kind, "a day", P2["ok"].sum(axis=1).groupby(P["days"].year).mean().round(0).astype(int).loc[first:].to_dict(), flush=True)
    return {c: k.backtest(P2, k.predict(P2, S2, use, B[use]), M, f"{first}-01-01", f"{y1}-12-31", be, **r.BOOK, heat=h, **kw) for c, (use, kw) in cases.items()}, B


def main(mode):
    y1, first, cut = r.SPAN[mode]; real = mode in ("design", "test", "last"); t0 = time.time()
    if mode in ("screen", "test", "last"):
        os.close(os.open(r.OUT / f"{mode}2.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    A, B = books(("stocks", y1, first, real, None, CASES)); print({y: dict(zip(USE, np.round(B[USE][y], 3).tolist())) for y in (first, y1)}, "sec", round(time.time() - t0), flush=True); O, _ = books(("others", y1, first, real, B, CASES)); report(mode, A, O, cut, time.time() - t0)


def report(mode, A, O, cut, sec):
    r.COUNT = COUNT; FF, T, days = r.factors(), {}, {}
    for c in CASES:
        both = A[c][ADD].add(O[c][ADD].reindex(A[c].index), fill_value=0.0)
        for g, o in (("both", both), ("stocks", A[c]), ("others", O[c])):
            T[f"{g} {c}"] = r.stats(o, FF, cut); days[f"{g} {c}"] = o.net
    pd.DataFrame(days).to_csv(r.OUT / f"daily2_{mode}.csv"); by = lambda c: days[c].groupby(days[c].index.year).apply(lambda x: bt.sharpe(x, 252)).round(2).to_dict()
    for g in ("both", "stocks", "others"): print(g, "net Sharpe by year", by(f"{g} FULL"))
    T = pd.DataFrame(T).T; print(T[["n", "gross", "sr", "sr_month", "sr_lo", "dsr", "t", "ret", "vol", "maxdd", "worst", "early", "late", "to", "lev", "held", "edge", "paid"]].astype(float).round(3).to_string()); low = lambda q: min(q.sr, q.sr_month, q.sr_lo); q, p, z, o = (T.loc[c] for c in ("both FULL", "both PLAIN", "both FULL x2", "others FULL"))
    bar = {"net Sharpe >= 1": low(q) >= 1, "alpha t >= 2": q.t >= 2, "both halves": min(q.early, q.late) > 0, "doubled costs > 0": low(z) > 0, "FULL above PLAIN": low(q) > low(p), "Deflated Sharpe >= 0.95": q.dsr >= .95, "others: net Sharpe >= 0.5 and t >= 2": o.sr >= .5 and o.t >= 2}; bar = {a: bool(b) for a, b in bar.items()}
    if mode == "last":
        bar = {"return > 0": bool(q.ret > 0), "net Sharpe >= 0.5": bool(q.sr >= .5)}
    print(bar, "ALL" if all(bar.values()) else "FAIL", "sec", round(sec)); r.log({"mode": mode + "2", "book": r.BOOK, "count": COUNT, "results": T.T.to_dict(), "bar": bar})


if __name__ == "__main__":
    main(sys.argv[1])
