"""The day-night engine abroad. Rules: reports_engine2/PREREG.md. Usage: run.py design [H ...]"""
import hashlib, importlib.util, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np, pandas as pd
from netspec.edge import engine as g, engine2 as e, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_engine2"
sp = importlib.util.spec_from_file_location("engine_run", ROOT / "scripts/engine/run.py"); r1 = importlib.util.module_from_spec(sp); sp.loader.exec_module(r1)
TMP = g.RAW / "v2"


def log(x):
    x["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_engine2/PREREG.md", "src/netspec/edge/engine.py", "src/netspec/edge/engine2.py", "scripts/engine2/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(x, default=float) + "\n")


def book(a):
    """US book over a stretch of years from cash, after five warm-up days."""
    (y0, y1), h, (bps, bor) = a; P = g.load(max(y0 - 2, 2004), y1); S = e.vols(P); F = {k: pd.read_parquet(TMP / f"us_{h}_{k}.parquet").pipe(lambda d: d.set_axis(d.columns.astype(int), axis=1)).reindex(index=P["days"], columns=P["ids"]).to_numpy(float) for k in ("night", "day")}
    E = g.exposures(P); R = g.factor_returns(P, E); return g.backtest(P, F, S, E, R, P["days"][np.searchsorted(P["days"].year, y0) - 5], f"{y1}-12-31", bps, bor, r1.RISK).loc[f"{y0}-01-01":]


def prepare():
    TMP.mkdir(exist_ok=True); P = g.load(2004, 2024); print("stocks", len(P["ids"]), "rows", int(P["ok"].sum().sum()), flush=True); W = g.peers(P); F, B, _ = e.forecasts(P, e.vols(P), W, 2006, 2024)
    print("columns: night 1, 5, 21, 126, 252; day 1, 5, 21, 126, 252; peers night 1, 21, day 1, 21 (x1000)")
    for h in F:
        for k in F[h]:
            pd.DataFrame(F[h][k], P["days"], P["ids"].astype(str)).to_parquet(TMP / f"us_{h}_{k}.parquet"); print(h, k, "2015Q1", np.round(B[h, k, 2015 * 4] * 1e3, 1).tolist(), "2024Q4", np.round(B[h, k, 2024 * 4 + 3] * 1e3, 1).tolist(), flush=True)


SPANS = [(2006, 2008), (2009, 2012), (2013, 2015), (2016, 2018), (2019, 2021), (2022, 2024)]


def design(h, cases=(("", (1.5, .005)), (" stress", (3.0, .01)))):
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as ex:
        O = list(ex.map(book, [(s, h, c) for _, c in cases for s in SPANS])); n = len(SPANS)
    R = {}
    for i, (tag, _) in enumerate(cases):
        o = pd.concat(O[i * n:(i + 1) * n])
        for nm, a, b, c in (("2006-2012", "2006", "2012", "2009-06-30"), ("2013-2018", "2013", "2018", "2015-12-31"), ("2019-2024", "2019", "2024", "2021-12-31"), ("2013-2024", "2013", "2024", "2018-12-31")):
            R[nm + tag] = r1.stats(o[a:b], c)
        if not tag:
            x = o.net * 10 / (o.net["2013":].std() * 252 ** .5); print(h, "net % by year at 10% vol", x.groupby(x.index.year).sum().round(1).to_dict()); q = o.groupby(o.index.year); print("edge per dollar traded, bps", (q.gross.sum() / q.to.sum() * 1e4).round(2).to_dict()); o.to_csv(OUT / f"us_{h}_daily.csv")
    print(pd.DataFrame(R).T[["vol", "gross", "night", "day", "sr", "sr_month", "sr_lo", "t", "alpha", "cost", "to", "lev", "maxdd", "worst", "held"]].astype(float).round(3).to_string(), flush=True); log({"mode": "design US", "H": h, "results": R})


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "design":
        [design(int(h)) for h in sys.argv[2:]]
