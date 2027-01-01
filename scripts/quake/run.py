"""Heat and quakes in single-stock options. Rules: reports_quake/PREREG.md. Usage: run.py design | pull | test | pull2025 | held   (test and held run once each, behind a lock)"""
import hashlib, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from netspec.edge import bt, quake as q, ratchet, seal
sys.path.insert(0, str(seal.ROOT / "scripts/kick")); import run as kick                       # factors() and dsr()

ROOT, OUT, KEEP = seal.ROOT, seal.ROOT / "reports_quake", seal.ROOT / "data/v2/raw/quake_panels"
COUNT = 1400                                                                                 # strategies and versions tried in the whole project, counted by the Deflated Sharpe
SPAN = {"design": (2003, 2012, "2007-12-31"), "test": (2013, 2024, "2018-12-31"), "held": (2025, 2025, "2025-04-30")}   # years of expiry traded, border between the halves
PART = {"design": (1997, 2012, "1998-07-01", "2012-12-21"), "test": (2010, 2024, "2012-12-22", "2024-12-20"), "held": (2022, 2025, "2024-12-21", "2025-08-15")}   # first and last year of stock data, first entry day, last expiry
CASES = {"LAW": ("law", .5, 5.), "LAW full spread": ("law", 1., 5.), "LAW x2": ("law", 1., 10.), "PLAIN": ("plain", .5, 5.), "KNOWN": ("known", .5, 5.)}


def panels(mode):
    KEEP.mkdir(exist_ok=True); o = []
    for m in ("design", "test", "held")[:("design", "test", "held").index(mode) + 1]:
        f = KEEP / f"{m}.parquet"
        if not f.exists():
            y0, y1, a, b = PART[m]; Z = q.panel(y0, y1, a, b); Z[Z.fri <= b].to_parquet(f, index=False)
        o.append(pd.read_parquet(f))
    return pd.concat(o, ignore_index=True)


def by_cycle(Z, years):
    """Factors summed over the days each cycle is open, and the average straddle."""
    F, Y = kick.factors(), Z[Z.fri.dt.year.isin(years)]; g = Y.groupby("fri").date.min(); X = pd.DataFrame({f: F[(F.index > a) & (F.index <= f)].sum() for f, a in g.items()}).T; X["straddle"] = q.average(Y); return X


def stats(o, F, cut):
    x = o.net; al, t, B = bt.alpha(x, F, 3); e = x.cumsum()
    return dict(cycles=len(x), gross=bt.sharpe(o.gross, 12), sr=bt.sharpe(x, 12), sr_lo=ratchet.lo_sharpe(x, lags=min(6, len(x) // 3)), dsr=kick.dsr(x, COUNT), alpha=al * 12, t=t, ret=x.mean() * 12, vol=x.std() * 12 ** .5, cost=o.cost.mean() * 12, n=o.n.mean(), capital=1 + o.k.mean(), won=(x > 0).mean(), maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), early=x[:cut].mean() * 12, late=x[cut:].mean() * 12), B


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_quake/PREREG.md", "src/netspec/edge/quake.py", "scripts/quake/run.py") if (ROOT / f).exists()}; e["time"] = time.strftime("%Y-%m-%d %H:%M")
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def main(mode):
    a, b, cut = SPAN[mode]; years = range(a, b + 1)
    if mode != "design":
        os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    Z = panels(mode); Y = Z.fri.dt.year; now = Y.isin(years); print("straddles", now.sum(), "entry days", Z.t[now].nunique(), "a day", round(now.sum() / Z.t[now].nunique()), "median half-spread", round(Z.hs[now].median(), 3)); tx, f = q.expected_trading(Z, years), {}; f["law"], W = q.walk(Z, years); f |= {r: q.walk(Z, years, r)[0] for r in q.RIVALS}; print(pd.DataFrame(W).drop("heat").astype(float).round(3).to_string())
    F, T, net = by_cycle(Z, years), {}, {}
    for c, (k, half, bp) in CASES.items():
        o = q.book(Z[now], f[k][now], tx[now], half, bp); T[c], B = stats(o, F, cut); net[c] = o.net
        if c == "LAW":
            print("loadings", B); o.to_csv(OUT / f"cycles_{mode}.csv"); print("net % of capital by year", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict())
    pd.DataFrame(net).to_csv(OUT / f"net_{mode}.csv"); T = pd.DataFrame(T); print(T.astype(float).round(3).to_string()); low = lambda c: min(T[c].sr, T[c].sr_lo); L = T["LAW"]
    bar = {"net Sharpe >= 1": low("LAW") >= 1, "alpha t >= 2": L.t >= 2, "both halves": min(L.early, L.late) > 0, "doubled costs > 0": low("LAW x2") > 0, "LAW above PLAIN and KNOWN": low("LAW") > max(low("PLAIN"), low("KNOWN")), "Deflated Sharpe >= 0.95": L.dsr >= .95} if mode != "held" else {"return > 0": L.ret > 0, "net Sharpe >= 0.5": L.sr >= .5}
    bar = {k: bool(v) for k, v in bar.items()}; print(bar); log({"mode": mode, "count": COUNT, "results": T.to_dict(), "constants": W, "bar": bar})


if __name__ == "__main__":
    {"pull": lambda: print(q.pull(2013, 2024)), "pull2025": lambda: print(q.pull(2025, 2025))}.get(sys.argv[1], lambda: main(sys.argv[1]))()
