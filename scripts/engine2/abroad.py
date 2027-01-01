"""The one test abroad. Rules: reports_engine2/PREREG.md. Usage: abroad.py check | test | last"""
import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd, run
from netspec.edge import bt, data, engine as g, engine2 as e, foreign as f, ratchet as rt

H, TOLD, RISK, CASES = 10, 8.0, run.r1.RISK, {"FULL": (1.5, .005), "FULL stress": (3.0, .01)}
SPAN = {"test": (2018, 2024, "2020-01-01", "2024-12-31", "2022-06-30"), "last": (2018, 2026, "2025-01-01", "2026-12-31", "2025-12-31")}


def market(a):
    """One market from cash at both cost levels, with its own factor returns."""
    m, mode = a; y0, y1, first, end, _ = SPAN[mode]; P = f.load(m, y0, y1); S = e.vols(P); C = pickle.load(open(run.TMP / "us_sums.pkl", "rb")); j = max(k[1] for k in C); C |= {(k, i): C[k, j] for k in ("night", "day") for i in range(j + 1, y1 * 4 + 4)}
    F, B, _ = e.forecasts(P, S, None, int(first[:4]) - 1, y1, (H,), prior=C); F = {k: v.astype(float) for k, v in F[H].items()}; E = f.exposures(P); R = f.factor_returns(P, E); D = P["days"]; s = D[D.searchsorted(pd.Timestamp(first)) - 5]
    O = {n: g.backtest(P, F, S, E, R, s, end, *c, RISK, plan=(TOLD, .01)).loc[first:end] for n, c in CASES.items()}
    n, d = (pd.DataFrame(np.nan_to_num(R[k][:, :4]), D) for k in ("night", "day")); avg = lambda k: P[k].where(P["ok"]).mean(axis=1)
    X = pd.DataFrame({"night": avg("night"), "day": avg("day"), "size": n[1] + d[1], "mom": n[2] + d[2], "vol": n[3] + d[3]}).add_prefix(m + "_").loc[first:end]; q = max(i for (_, _, i) in B)
    return m, O, X, {k: np.round(B[H, k, q] * 1e3, 1).tolist() for k in ("night", "day")}


def stats(o, X, cut):
    if o.net.std() == 0:
        return {"n": len(o), "held": 0.0}  # the engine found nothing worth its cost
    x = o.net; k = .10 / (x.std() * 252 ** .5); z = x * k; c = z.cumsum(); us = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).rename(columns=str.strip).drop(columns="RF")
    a, t, _ = bt.alpha(z, us.reindex(o.index).fillna(0.0).join(X.fillna(0.0)), 10); m = z.groupby(z.index + pd.offsets.MonthEnd(0)).sum(); s = lambda v: bt.sharpe(v, 252)
    return dict(n=len(x), vol=x.std() * 252 ** .5, gross=s(o.gross), night=s(o.night), day=s(o.day), sr=s(x), sr_month=bt.sharpe(m, 12), sr_lo=rt.lo_sharpe(m), t=t, alpha=a * 252, cost=o.cost.mean() * k * 252, to=o.to.mean() * k, lev=(o.lev * k).mean(), maxdd=(c - c.cummax().clip(lower=0)).min(), worst=z.min(), early=z[:cut].mean() * 252, late=z[pd.Timestamp(cut) + pd.Timedelta(days=1):].mean() * 252, held=o.held.mean())


def check():
    """Counts only: no strategy return and no average return is printed."""
    for m in f.MARKET:
        P = f.load(m, 2018, 2024); ok = P["ok"]; y = P["days"].year; r = (1 + P["night"]) * (1 + P["day"]) - 1
        print(m, "from", P["days"][0].date(), "days", len(ok), "stocks per day", ok.sum(axis=1).groupby(y).mean().round(0).to_dict(), "least", int(ok["2020":].sum(axis=1).min()), "| no open", round(float((ok & ~P["open"]).sum().sum() / ok.sum().sum()), 4), "| no return", round(float((ok & P["night"].isna()).sum().sum() / ok.sum().sum()), 5), "| moves above 40%", int((r.abs() > .4).where(ok, False).sum().sum()),
              "| typical size of a night and a day move, bps", round(float(P["night"].where(ok).abs().stack().median()) * 1e4), round(float(P["day"].where(ok).abs().stack().median()) * 1e4), "| sector known", round(float(P["sic"].notna().mean()), 3), flush=True)


def once(mode):
    y0, y1, first, end, cut = SPAN[mode]; os.close(os.open(run.OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as ex:
        Z = list(ex.map(market, [(m, mode) for m in f.MARKET]))
    pickle.dump(Z, open(run.OUT / f"{mode}_markets.pkl", "wb")); X = pd.concat([z[2] for z in Z], axis=1); O, R = {}, {}
    for n in CASES:
        O[n] = pd.concat([z[1][n] for z in Z]).groupby(level=0).sum(); R[n] = stats(O[n], X.reindex(O[n].index), cut)
    for m, o, x, b in Z:
        R[m] = stats(o["FULL"], x, cut); print(m, "coefficients x1000", b)
    print(pd.DataFrame(R).T.astype(float).round(3).to_string()); o = O["FULL"]; k = .10 / (o.net.std() * 252 ** .5); q = o.groupby(o.index.year); print("net % by year at 10% vol", (q.net.sum() * k * 100).round(1).to_dict(), "| edge per dollar traded, bps", (q.gross.sum() / q.to.sum() * 1e4).round(2).to_dict())
    r, w = R["FULL"], R["FULL stress"]; d = run.r1.dsr(o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(), 70); o.to_csv(run.OUT / f"{mode}_daily.csv")
    bar = {"return > 0": r["alpha"] is not None and o.net.sum() > 0, "Sharpe >= 0.5": min(r["sr"], r["sr_month"]) >= .5} if mode == "last" else {"Sharpe >= 1": min(r["sr"], r["sr_month"]) >= 1, "Lo >= 1": r["sr_lo"] >= 1, "alpha t >= 2": r["t"] >= 2, "both halves": min(r["early"], r["late"]) > 0, "stress > 0": w["sr"] > 0, "Deflated Sharpe": d >= .95}
    bar = {a: bool(b) for a, b in bar.items()}; print("Deflated Sharpe (70)", round(d, 3), bar, "PASS" if all(bar.values()) else "FAIL"); run.log({"mode": "abroad " + mode, "results": R, "dsr": d, "bar": bar})


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else once(sys.argv[1])
