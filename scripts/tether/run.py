"""Portfolio of tethers. `cal`: 2002-2012. `test`: once on 2013-2024. Rules: reports_tether/PREREG.md."""
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import norm
from netspec.edge import bt, cef, data, onsager as on, seal, trap, volosc as v

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_tether"
ME = pd.offsets.MonthEnd
CODE = ["cef", "onsager", "trap", "volosc"]


def funds(y0, y1, a, b):
    p = json.load(open(ROOT / "reports_cef/onsager_params.json"))["M"]["FULL"]
    S = on.states(b, "M")
    f = lambda **k: on.backtest(S, p["coef"], p["H"], a, b, 12, scale=p["scale"], **k).set_index("entry").net
    return [x.set_axis(x.index + ME(0)) for x in (f(), f(mult=1.5, borrow=.06))]


def takeovers(y0, y1, a, b):
    c = json.load(open(ROOT / "reports_trap/frozen.json"))
    M = trap.load(y0, y1); Z = trap.signals(M)
    H = trap.positions(M, Z, trap.cold(Z, trap.bath(M, Z), c["own"], c["bath"]))
    return [trap.backtest(M, H, a, b, m).net for m in (1.0, 2.0)]


def options(y0, y1, a, b):
    X = v.index_leg(y0, y1)
    f = lambda *k: v.collective(X, dict.fromkeys(X.index), None, None, "1990-01-01", b, *k).net
    return [x.set_axis(x.index + ME(0)) for x in (f(), f(1.0, 2.0))]


def sleeves(y0, y1, a, b):
    fs = dict(funds=funds, takeovers=takeovers, options=options)
    with ProcessPoolExecutor(3) as ex:
        r = {k: ex.submit(f, y0, y1, a, b) for k, f in fs.items()}
        r = {k: x.result() for k, x in r.items()}
    m = pd.date_range(a, b, freq="ME")
    return [pd.DataFrame({k: x[i].groupby(level=0).sum() for k, x in r.items()}).reindex(m).fillna(0.0) for i in (0, 1)]


def factors(ix):
    f = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))
    f.columns = [c.strip() for c in f.columns]
    f = np.expm1(np.log1p(f[cef.FAC].fillna(0)).groupby(f.index + ME(0)).sum())
    return f.assign(MktLag=f["Mkt-RF"].shift(1)).reindex(ix)


def stats(x):
    a, t, be = bt.alpha(x, factors(x.index), 6)
    e = x.cumsum()
    return dict(sr=bt.sharpe(x, 12), ann=x.mean() * 12, vol=x.std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), pos=(x > 0).mean(), alpha=a * 12, t=t,
                beta=np.polyfit(factors(x.index)["Mkt-RF"], x, 1)[0], skew=x.skew())


def dsr(x, n):
    s, T = x.mean() / x.std(), len(x)
    top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(T - 1)
    return norm.cdf((s - top) * np.sqrt(T - 1) / np.sqrt(1 - x.skew() * s + (x.kurt() + 2) / 4 * s ** 2))


def early(R):
    """Option cycles moved to the month before they expire."""
    return R.assign(options=R.options.shift(-1)).dropna()


def table(R, Z, k):
    P, ex = (R * k).sum(axis=1), (R * k)[["takeovers", "options"]].sum(axis=1)
    rows = {"PORTFOLIO": stats(P), "options one month earlier": stats((early(R) * k).sum(axis=1)), "stress": stats((Z * k).sum(axis=1)), "without funds": stats(ex)}
    rows.update({c: stats(R[c] * k[c]) for c in R})
    return P, rows


def show(P, R, rows):
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("sleeve correlations", R.corr().round(2).to_numpy()[np.triu_indices(3, 1)].tolist(), "(funds-takeovers, funds-options, takeovers-options)")
    print("net by year %", (P.groupby(P.index.year).sum() * 100).round(1).to_dict())


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ["reports_tether/PREREG.md", "scripts/tether/run.py"] + [f"src/netspec/edge/{c}.py" for c in CODE]}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def cal():
    R, Z = sleeves(1997, 2012, "2002-01-01", "2012-12-31")
    k = 1 / R.std()
    k *= 0.05 / ((R * k).sum(axis=1).std() * 12 ** .5)
    P, rows = table(R, Z, k); show(P, R, rows)
    r = rows["PORTFOLIO"]
    go = bool(min(r["sr"], rows["options one month earlier"]["sr"]) >= 1 and r["t"] >= 2 and rows["stress"]["ann"] > 0)
    print("scales", k.round(2).to_dict(), "| STOP BAR:", "continue" if go else "DROP")
    json.dump(k.to_dict(), open(OUT / "frozen.json", "w"))
    log({"mode": "cal", "scales": k.to_dict(), "results": rows, "continue": go})


def test():
    a, b, k = "2013-01-01", "2024-12-31", pd.Series(json.load(open(OUT / "frozen.json")))
    R, Z = sleeves(2012, 2024, a, b)
    n = (R != 0).sum(); print("months with a result", n.to_dict())
    assert len(R) == 144 and n.min() >= 130, "data problem: stop before the run is used"
    os.close(os.open(OUT / "test_2013_2024.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # one run only
    P, rows = table(R, Z, k)
    rows["2013-2018"], rows["2019-2024"] = stats(P[:"2018"]), stats(P["2019":])
    show(P, R, rows)
    r = rows["PORTFOLIO"]; low = min(r["sr"], rows["options one month earlier"]["sr"]); d = {m: dsr(P, m) for m in (20, 100)}
    print("Deflated Sharpe:", {m: round(float(x), 3) for m, x in d.items()})
    bar = {"net Sharpe >= 1": low >= 1, "alpha t >= 2": r["t"] >= 2, "halves > 0": min(rows["2013-2018"]["ann"], rows["2019-2024"]["ann"]) > 0, "stress > 0": rows["stress"]["ann"] > 0, "DSR >= 0.95": d[20] >= 0.95}
    bar = {m: bool(x) for m, x in bar.items()}
    print(bar, "PASS" if all(bar.values()) else "FAIL")
    R.assign(portfolio=P).to_csv(OUT / "test_monthly.csv")
    log({"mode": "test", "results": rows, "dsr": d, "bar": bar})


if __name__ == "__main__":
    {"cal": cal, "test": test}[sys.argv[1]]()
