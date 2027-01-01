"""Moments of the day's trade cloud as states of the day-night book. 2004-2012. Steps: feat (build states), fit (forecasts), book (cost-aware book)."""
import numpy as np, pandas as pd, sys, time, gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from netspec.edge import engine as g, bt
M = Path("data/v2/raw/micro"); O = Path(__file__).parent / "mp"; eps = 1e-9
KNOWN = ["night", "morning", "afternoon", "last place", "range place", "kick", "flow"]; 
def features(P):
    D, ids = P["days"], P["ids"]; names, out = None, None; sd = (P["night"] + P["day"]).clip(-.25, .25).rolling(60, min_periods=40).std().shift().clip(lower=.005)
    for y in range(2004, 2013):
        d = pd.read_parquet(M / f"{y}.parquet"); o = [x for x in d if d[x].dtype == object]; d[o] = d[o].astype("float32"); x = pd.read_parquet(M / f"x{y}.parquet"); d = d.merge(x, on=["date", "permno"]); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k].reset_index(drop=True), i[k], j[k]; s = sd.to_numpy()[i, j]
        v = d.total_vol_m.astype(float) - d.csize.fillna(0) - d.osize.fillna(0); dol = d.total_dollar_m.astype(float) - d.csize.fillna(0) * d.cprc - d.osize.fillna(0) * d.oprc; n = d.total_n_trades_m - 2; vw = dol / v.where(v > 0); av = (d.avg_price_m.astype(float) * d.total_n_trades_m - d.cprc.fillna(0) - d.oprc.fillna(0)) / n.where(n > 20); at = lambda p: np.log(p / vw) / s; tot = d.total_dollar_m
        F = {"night": P["night"].to_numpy()[i, j] / s, "morning": np.log(d.mid_1pm / d.mid_after_open) / s, "afternoon": np.log(d.mid_4pm / d.mid_1pm) / s, "last place": at(d.mid_4pm), "range place": (d.mid_4pm - d.price_low_m) / (d.price_high_m - d.price_low_m + eps), "kick": np.log(d.cprc / d.mid_4pm) / s, "flow": (d.buy_dv_lr - d.sell_dv_lr) / tot,
             "mass dipole": at(av), "buys count": at(d.avg_buy_price_lr), "buys mass": at(d.vwavg_buy_price_lr), "sells count": at(d.avg_sell_price_lr), "sells mass": at(d.vwavg_sell_price_lr), "buys 20k": at(d.avg_buy_price_inst20k), "sells 20k": at(d.avg_sell_price_inst20k), "buys 50k": at(d.avg_buy_price_inst50k), "sells 50k": at(d.avg_sell_price_inst50k), "buys retail": at(d.avg_buy_price_retail), "sells retail": at(d.avg_sell_price_retail),
             "charge retail": (d.buy_dv_retail - d.sell_dv_retail) / tot, "charge 20k": (d.buy_dv_inst20k - d.sell_dv_inst20k) / tot, "charge 50k": (d.buy_dv_inst50k - d.sell_dv_inst50k) / tot, "charge count": (d.buynumtrades_lr - d.sellnumtrades_lr) / d.total_n_trades_m, "charge tick": (d.buy_dv_tick - d.sell_dv_tick) / tot, "book tilt": (d.nbbqty_4pm - d.nboqty_4pm) / (d.nbbqty_4pm + d.nboqty_4pm),
             "spread of cloud": np.log(d.price_high_m / d.price_low_m) / s, "before open": at(d.vw_price_b), "high": at(d.price_high_m), "low": at(d.price_low_m), "open": at(d.mid_after_open), "noon": at(d.mid_1pm)}
        if out is None: names = list(F); out = np.full((len(D), len(ids), len(F)), np.nan, "float32")
        for q, a in enumerate(F.values()): out[i, j, q] = np.asarray(a, "float32")
        print(y, len(d), end=" ", flush=True); del d, F; gc.collect()
    ok = P["ok"].to_numpy(); out[~np.isfinite(out)] = np.nan
    for q in range(len(names)):
        r = pd.DataFrame(np.where(ok, out[:, :, q], np.nan)).rank(axis=1, pct=True).to_numpy(); out[:, :, q] = np.nan_to_num((r - .5) * 12 ** .5)
    np.save(O / "X.npy", out); pd.Series(names).to_csv(O / "names.csv", index=False, header=False)
SETS = {"A old states": ([], []), "B plus day known": (KNOWN, []), "C plus moments": (KNOWN + ["mass dipole", "buys count", "buys mass", "sells count", "sells mass", "buys 20k", "sells 20k", "buys 50k", "sells 50k", "buys retail", "sells retail", "charge retail", "charge 20k", "charge 50k", "charge count", "charge tick", "book tilt", "spread of cloud", "before open", "high", "low", "open", "noon"], [])}
def fit():
    P = g.load(2004, 2012); X, S_ = g.states(P); Z = np.load(O / "X.npy", mmap_mode="r"); nm = pd.read_csv(O / "names.csv", header=None)[0].tolist(); ok = P["ok"].to_numpy(); yr = P["days"].year.to_numpy()
    for lab, (use, _) in SETS.items():
        A = np.concatenate([X[:, :, :8]] + [np.asarray(Z[:, :, [nm.index(u)]]) for u in use], -1) if use else X[:, :, :8]; F, B = g.forecasts(P, A, S_, 2006, 2012); k = lab[0]
        for h in F:
            np.save(O / f"f_{k}_{h}.npy", F[h].astype("float32")); e = P[h].sub(P[h].where(P["ok"]).mean(axis=1), axis=0).shift(-1).to_numpy(); m = np.isfinite(F[h]) & np.isfinite(e); ic = [np.corrcoef(pd.Series(F[h][t][m[t]]).rank(), pd.Series(e[t][m[t]]).rank())[0, 1] for t in range(len(e)) if m[t].sum() > 100]; ty = [yr[t] for t in range(len(e)) if m[t].sum() > 100]; print(lab, h, "IC by year x100", (pd.Series(ic).groupby(ty).mean() * 100).round(1).to_dict(), flush=True)
            if k == "C": b = np.mean([B[h, j] for j in range(2006 * 4, 2013 * 4)], 0) * 1e3; print("   ", dict(zip(use, b[8:].round(1))))
        del A; gc.collect()
def book(a):
    k, y0, y1, bps, plan, risk = a; P = g.load(y0 - 2, y1); _, S_ = g.states(P); P0 = pd.read_pickle(O / "axes.pkl"); F = {h: pd.DataFrame(np.load(O / f"f_{k}_{h}.npy"), P0[0], P0[1]).reindex(index=P["days"], columns=P["ids"]).to_numpy().astype(float) for h in ("night", "day")}; E = g.exposures(P); R = g.factor_returns(P, E)
    return g.backtest(P, F, S_, E, R, P["days"][np.searchsorted(P["days"].year, y0) - 5], f"{y1}-12-31", bps, .005, risk, plan=plan).loc[f"{y0}-01-01":]
if __name__ == "__main__":
    t0 = time.time()
    if "feat" in sys.argv: P = g.load(2004, 2012); pd.to_pickle((P["days"], P["ids"]), O / "axes.pkl"); features(P); print("feat", round(time.time() - t0))
    if "fit" in sys.argv: fit(); print("fit", round(time.time() - t0))
    if "book" in sys.argv:
        J = [(k, y, y + 1 if y < 2012 else 2012, 1.5, (3.0, .01), 230.0) for k in "ABC" for y in (2006, 2008, 2010, 2012)]
        with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as ex: Q = list(ex.map(book, J))
        for n, k in enumerate("ABC"):
            o = pd.concat(Q[n * 4:n * 4 + 4]); o.to_csv(O / f"daily_{k}.csv"); s = lambda x: round(bt.sharpe(x, 252), 2); h = o.groupby(o.index.year); m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); print(k, "gross", s(o.gross), "net", s(o.net), "monthly", round(bt.sharpe(m, 12), 2), "at 3bp", s(o.net - o.to * 1.5e-4), "vol", round(o.net.std() * 252 ** .5, 3), "turnover", round(o.to.mean(), 2), "| net by year", {y: s(x.net) for y, x in h}, "| bps per $", (h.gross.sum() / h.to.sum() * 1e4).round(2).to_dict())
        print("book", round(time.time() - t0))
