"""US design: the doubled-cost case alone for one memory length and a told cost. Usage: stress.py H told_bps charged_bps borrow"""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd, run
from netspec.edge import engine as g, engine2 as e


def book(a):
    (y0, y1), h, told, bps, bor = a; P = g.load(max(y0 - 2, 2004), y1); S = e.vols(P); F = {k: pd.read_parquet(run.TMP / f"us_{h}_{k}.parquet").pipe(lambda d: d.set_axis(d.columns.astype(int), axis=1)).reindex(index=P["days"], columns=P["ids"]).to_numpy(float) for k in ("night", "day")}
    E = g.exposures(P); R = g.factor_returns(P, E); return g.backtest(P, F, S, E, R, P["days"][np.searchsorted(P["days"].year, y0) - 5], f"{y1}-12-31", bps, bor, run.r1.RISK, plan=(told, .01)).loc[f"{y0}-01-01":]


if __name__ == "__main__":
    h, told, bps, bor = int(sys.argv[1]), *map(float, sys.argv[2:5])
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as ex:
        o = pd.concat(ex.map(book, [(s, h, told, bps, bor) for s in run.SPANS[2:]]))
    R = {f"{a}-{b}": run.r1.stats(o[a:b], c) for a, b, c in (("2013", "2018", "2015-12-31"), ("2019", "2024", "2021-12-31"), ("2013", "2024", "2018-12-31"))}
    print("H", h, "told", told, "charged", bps, bor); print(pd.DataFrame(R).T[["vol", "gross", "sr", "sr_month", "sr_lo", "t", "alpha", "cost", "to", "lev", "maxdd"]].astype(float).round(3).to_string()); run.log({"mode": "design US stress", "H": h, "told": told, "charged": [bps, bor], "results": R})
