"""Kicked oscillator in the closing auction. Rules: reports_kick/PREREG.md. Usage: run.py sim | design | screen | test   (screen and test run once each, behind a lock)"""
import hashlib, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import norm
from netspec.edge import bt, data, kick as k, ratchet, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_kick"
SPAN = {"sim": (2012, 2006, "2009-06-30"), "design": (2012, 2010, "2011-06-30"), "screen": (2024, 2013, "2018-12-31"), "test": (2024, 2013, "2018-12-31"), "last": (2026, 2025, "2025-12-31")}  # last year, first traded year, border between the halves
COUNT, BOOK = 100, dict(risk=40.0, leave=.5)  # strategies counted by the Deflated Sharpe; trading rule chosen on design years
CASES = {"FULL": {}, "FULL x2": dict(mult=2.0), "FULL 10M": dict(capital=1e7), "FULL 250M": dict(capital=2.5e8), "PLAIN": {}, "PLAIN x2": dict(mult=2.0)}


def factors():
    f = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).drop(columns="RF").rename(columns=str.strip); return f.dropna()


def spy(y0, y1):
    d = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "data/v2/raw/driven").glob("crsp_*.parquet"))]); d = pd.concat([d[d.ticker == "SPY"][["date", "ret"]]] + [pd.read_parquet(k.RAW / f"crsp_others_{y}.parquet", columns=["permno", "date", "ret"]).query("permno == 84398")[["date", "ret"]] for y in range(2025, y1 + 1)]).drop_duplicates("date").set_index("date").ret.sort_index(); return d[(d.index.year >= y0) & (d.index.year <= y1)]


def stats(o, F, cut):
    x = o.net; al, t, B = bt.alpha(x, F, 10); m = x.groupby(x.index + pd.offsets.MonthEnd(0)).sum(); e = x.cumsum()
    return dict(n=len(x), gross=bt.sharpe(o.gross, 252), sr=bt.sharpe(x, 252), sr_month=bt.sharpe(m, 12), sr_lo=ratchet.lo_sharpe(m), dsr=dsr(m, COUNT), t=t, alpha=al * 252, ret=x.mean() * 252, vol=x.std() * 252 ** .5, cost=o.cost.mean() * 252, impact=o.impact.mean() * 252, to=o.to.mean(), lev=o.lev.mean(), held=o.held.mean(), hedge=o.hedge.abs().mean(),
                maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), early=x[:cut].mean() * 252, late=x[cut:].mean() * 252, edge=o.gross.sum() / o.to.sum() * 1e4, paid=o.cost.sum() / o.to.sum() * 1e4)


def dsr(x, n):
    """Chance that the true monthly Sharpe beats the best of n worthless strategies."""
    z, T = x.mean() / x.std(), len(x); top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(T - 1)
    return norm.cdf((z - top) * np.sqrt(T - 1) / np.sqrt(1 - x.skew() * z + (x.kurt() + 2) / 4 * z ** 2))


def jitter(F, P, D, ids, seed=0, kind="stocks"):
    """Quotes as of 15:59:50 imitated from those of 16:00: each is moved back by a draw from the last-ten-second moves measured on the pulled days of 2010-2012, in daily standard deviations."""
    i = np.flatnonzero((D.year >= 2010) & (D.year <= 2012)); A, got = k.anchored({n: F[n] for n in ("cb", "ca")}, D[i], ids, kind); z = ((F["cb"] + F["ca"]) / (A["cb"] + A["ca"]) - 1).loc[got] / P["sd"].loc[got]; z = z.where(P["ok"].loc[got]); z = z.sub(z.mean(axis=1), axis=0).stack().dropna().to_numpy(); z = z[np.abs(z) < 1]
    e = np.random.default_rng(seed).choice(z, P["ok"].shape) * P["sd"].to_numpy(); return {**F, "cb": F["cb"] * (1 - e), "ca": F["ca"] * (1 - e)}


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_kick/PREREG.md", "reports_kick/PREREG2.md", "src/netspec/edge/kick.py", "scripts/kick/run.py", "scripts/kick/run2.py") if (ROOT / f).exists()}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def main(mode):
    y1, first, cut = SPAN[mode]; t0 = time.time(); say = lambda *a: print(*a, "sec", round(time.time() - t0), flush=True)
    if mode in ("screen", "test"):
        os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    F, D, ids = k.load(2004, y1); P = k.panel(F, D, ids); S = k.states(P, k.peers(P)); years = range(first, y1 + 1); assert D[-1].year <= y1; say("loaded")
    if mode in ("sim", "screen"):
        F2 = jitter(F, P, D, ids)
    else:
        F2, got = k.anchored(F, D, ids); want = D[(D.year >= first) & ~k.half_days(D)]; say("days with 15:59:50 quotes", len(got.intersection(want)), "of", len(want))
    P2 = k.panel(F2, D, ids); S2 = k.states(P2, k.peers(P2), P, k.NOISE); be = k.betas(P, M := spy(2003, y1)); FF, T, days = factors(), {}, {}; say("stocks a day", P2["ok"].sum(axis=1).groupby(D.year).mean().round(0).astype(int).to_dict())
    for name, use in (("FULL", k.NAMES), ("PLAIN", k.OWN)):
        B = k.fit(P, S, use, years); f = k.predict(P2, S2, use, B); print(name, {y: np.round(B[y], 3).tolist() for y in (first, y1)})
        for c, kw in CASES.items():
            if c.split()[0] == name:
                o = k.backtest(P2, f, M, f"{first}-01-01", f"{y1}-12-31", be, **BOOK, **kw); T[c] = stats(o, FF, cut); days[c] = o.net
    say("net Sharpe by year", days["FULL"].groupby(days["FULL"].index.year).apply(lambda x: bt.sharpe(x, 252)).round(2).to_dict()); pd.DataFrame(days).to_csv(OUT / f"daily_{mode}.csv")
    T = pd.DataFrame(T).T; print(T.astype(float).round(3).T.to_string()); r, p, z = T.loc["FULL"], T.loc["PLAIN"], T.loc["FULL x2"]; low = lambda q: min(q.sr, q.sr_month, q.sr_lo)
    bar = {"net Sharpe >= 1": low(r) >= 1, "alpha t >= 2": r.t >= 2, "both halves": min(r.early, r.late) > 0, "doubled costs > 0": low(z) > 0, "FULL above PLAIN": low(r) > low(p), "Deflated Sharpe >= 0.95": r.dsr >= .95}; bar = {a: bool(b) for a, b in bar.items()}; print(bar)
    log({"mode": mode, "book": BOOK, "count": COUNT, "results": T.T.to_dict(), "bar": bar})


if __name__ == "__main__":
    main(sys.argv[1])
