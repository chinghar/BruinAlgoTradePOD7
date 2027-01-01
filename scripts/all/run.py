"""Portfolio of every registered idea. Rules: reports_all/PREREG.md. Usage: run.py design [names] | late [names] | test
`design` rebuilds each sleeve on its own early years and compares it with the registered Sharpe; `late` stores 2013-2024 without printing any return; `test` combines them once."""
import hashlib, importlib.util, json, os, sys
import numpy as np, pandas as pd
from netspec.edge import bt, ratchet as rt, seal

ROOT, OUT, ME = seal.ROOT, seal.ROOT / "reports_all", pd.offsets.MonthEnd


def mod(p):
    s = importlib.util.spec_from_file_location("m_" + p.replace("/", "_"), ROOT / "scripts" / p / "run.py" if "." not in p else ROOT / "scripts" / p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


js = lambda p: json.load(open(ROOT / p))
month = lambda x: x.groupby(pd.DatetimeIndex(x.index).normalize() + ME(0)).sum()
span = lambda late: ("2013-01-01", "2024-12-31") if late else (None, "2012-12-31")


def funds(late):
    return mod("tether").funds(None, None, span(late)[0] or "2002-01-01", span(late)[1])


def takeovers(late):
    return mod("tether").takeovers(*((2012, 2024) if late else (1997, 2012)), span(late)[0] or "2002-01-01", span(late)[1])


def options(late):
    x = mod("tether").options(*((2012, 2024) if late else (1997, 2012)), None, span(late)[1])
    return [y[span(late)[0] or "2002-01-01":] for y in x]


def spacs(late):
    M = rt.load(2024 if late else 2012); H = rt.holdings(M)
    return [rt.backtest(M, H, span(late)[0] or "2005-01-01", span(late)[1], m).net for m in (1.0, 2.0)]


def carry(late):
    return mod("contract").coins(*(("2023-01-01", "2024-12-31") if late else ("2020-01-01", "2022-12-31")))[:2]


def flows(late):
    from netspec.edge import driven as d
    r = mod("driven"); Q, ret, prc, first = d.load([(2004, 2012)] + [(2013, 2024)] * late); P = d.panel(Q, ret, prc); B = d.positions(P, d.auction_calendar(first, P["days"])); _, rf = r.factors(P)
    return [d.backtest(P, B["ALL"], rf, span(late)[0] or "2005-07-01", span(late)[1], m).net for m in (1.0, 2.0)]


def cooling(late):
    from netspec.edge import close, cooling as c, data
    S = c.surface((1996, 2012), *[(2013, 2024)] * late); r, _ = close.crsp(1998, 2012); R = c.synthetic(S).join(r["SPY"]).loc["1998-01-01":"2012-12-31"]
    if late:
        real, _ = c.funds((2013, 2024)); R = pd.concat([R, real[real.index <= S.index[-1]]])
    W = mod("cooling").books(S, R, 1998, 2000)[0]["FULL"]; rf = data.kf("F-F_Research_Data_5_Factors_2x3_daily").RF
    return [c.backtest(W, R, rf, span(late)[0] or "2000-02-01", span(late)[1], m).net for m in (1.0, 2.0)]


def closing(late):
    from netspec.edge import close as c
    ret, prc = c.crsp_all([(2013, 2024)] * late); P = c.panel(c.quotes("2004-01-01", span(late)[1]), ret, prc, auction=True); S, h = c.split(P); f, _ = c.forecast(P, S, h, hot=False)
    return [c.backtest(P, f, span(late)[0] or "2006-01-01", span(late)[1], m).net for m in (1.0, 2.0)]


def abroad(late):
    from netspec.edge import abroad as a
    D = mod("abroad/design.py")
    if late:
        U, X = a.load([(1992, 2012), (1997, 2012), (2013, 2024)]); X = X[:, D.USE]; assert not ((U.excntry == "USA") & (U.eom < "1997-01-01")).any()
        M = a.moments(U, X, np.column_stack([a.outcomes(U, h) for h in (1, 3, 6)])); g = [a.forecasts(U, X, M, [1, 3, 6], .1, 2002, 2024, home_out=h)[:, 0] for h in (True, "only")]; del X, M
        f, _ = a.calibrate(U, a.witness(*g)); k = (U.m >= 2007 * 12).to_numpy(); U, f = U[k].reset_index(drop=True), f[k]; B = a.exposures(U); FR = a.factor_returns(U, B)
    else:
        U, B, FR, _ = D.ready(); f, _ = a.calibrate(U, a.witness(*[np.load(a.RAW / f"f_design_0.1_{t}.npy")[:, 0] for t in ("out", "home")]))
    m = (2013 * 12, 2024 * 12 + 11) if late else (2002 * 12 + 1, 2012 * 12 + 11)
    return [a.backtest(U, f, B, FR, 3.1764857, *m, x, x).net for x in (1.0, 2.0)]


def world(late):
    from netspec.edge import world as w
    p = js("reports_world/frozen.json")["FULL"]; d = w.load(1990, 2012)
    if late:
        d = pd.concat([d[d.eom >= "2006-12-31"], w.load(2013, 2024)], ignore_index=True)
    u, X = w.signals(d, True); B, FR = w.prepare(u); f = X[list(p["coef"])].to_numpy() @ np.array(list(p["coef"].values()))
    return [w.backtest(u, f, B, FR, p["T"], span(late)[0] or "1995-01-01", span(late)[1], scale=p["scale"], **k).net for k in ({}, dict(bps=30.0, borrow=.01))]


def _panel(late):
    from netspec.edge import volosc as v
    return v.panel(2011, 2024, "2012-12-01") if late else pd.read_pickle(ROOT / "data/v2/edge/volosc_1997_2012.pkl")


def volgap(late):
    from netspec.edge import volosc as v
    S, c = _panel(late), js("reports_vol/frozen.json")["coefs"]["FULL"]
    return [v.backtest(S, c, "SLIP", span(late)[0] or "1998-07-01", span(late)[1], x).net for x in (.5, 1.0)]


def _index(late):
    from netspec.edge import volosc as v
    return v.index_leg(*((2012, 2024) if late else (1997, 2012)))


def indexstock(late):
    from netspec.edge import volosc as v
    S, c, X = _panel(late), js("reports_vol/frozen.json")["coefs"]["FULL"], _index(late)
    return [v.modes(S, X, c, "TOP", span(late)[0] or "1998-07-01", span(late)[1], x).net for x in (.5, 1.0)]


def indexnet(late):
    from netspec.edge import volosc as v
    L = [json.loads(x) for x in open(ROOT / "reports_vol/trials.jsonl")]; p = [e for e in L if e.get("mode") == "collective_cal"][-1]["params"]["FULL"]
    Z, X = v.relaxation(*((2011, 2024, "2012-12-01") if late else (1997, 2012, "1998-07-01"))) if not late else _relax(), _index(late)
    return [v.collective(X, Z, np.array(p["be"]), [0, 1, 2, 3], span(late)[0] or "1998-07-01", span(late)[1], *x, mean=p["mean"]).net for x in ((.5, 1.0), (1.0, 2.0))]


def _relax():
    """relaxation() reads one index-price file named after its years; the later file starts in 2012, so the two are joined under the name it expects."""
    from netspec.edge import volosc as v
    f = v.RAW / "spx_px_2011_2024.parquet"
    if not f.exists():
        a, b = pd.read_parquet(v.RAW / "spx_px_1997_2012.parquet"), pd.read_parquet(v.RAW / "spx_px_2012_2024.parquet"); pd.concat([a[a.date.between("2011-01-01", "2011-12-31")], b]).to_parquet(f)
    return v.relaxation(2011, 2024, "2012-12-01")


def auctions(late):
    from netspec.edge import string as s
    p = js("reports_tsy/frozen_auctions.json"); B = s.benchmark(1997, 2024 if late else 2012); V = s.velocity(len(B["days"]), B["A"], p["tau"], p["l"]); a, b = span(late)
    return [s.auction_book(B, V, a or "1998-01-01", b, *k, scale=p["scale"]["FULL"])[0].net for k in ((1.0,), (2.0, .0050))]


def _coins(late, key, cols):
    from netspec.edge import coins as c, perp
    P, K = c.panel(perp.load(2020, 2024 if late else 2022)); f, T, _ = c.forecasts(P, getattr(c, cols)); a, b = ("2023-01-01", "2024-12-31") if late else ("2021-01-01", "2022-12-30")
    return [c.backtest(P, K, f, T, a, b, m, js(f"reports_{key}/frozen.json")["scale"]["FULL"]).net for m in (1.0, 2.0)]


def coins(late):
    return _coins(late, "coins", "FULL")


def pressure(late):
    return _coins(late, "pressure", "PRESSURE")


def modes(late):
    from netspec.edge import coins as c, modes as o, perp
    M = perp.load(2020, 2024 if late else 2022); P, _ = c.panel(M); w = o.targets(M, P, 3); a, b = ("2023-01-01", "2024-12-31") if late else ("2020-07-01", "2022-12-30")
    return [o.backtest(P, w, a, b, m).net for m in (1.0, 2.0)]


READ = dict(funds=funds, takeovers=takeovers, options=options, spacs=spacs, carry=carry, flows=flows, cooling=cooling)
FRESH = dict(closing=closing, abroad=abroad, world=world, volgap=volgap, indexstock=indexstock, indexnet=indexnet, auctions=auctions, coins=coins, pressure=pressure, modes=modes)
ALL, COIN = {**READ, **FRESH}, ("carry", "coins", "pressure", "modes")
CODE = ["reports_all/PREREG.md", "scripts/all/run.py"]


def build(name, late):
    x, z = [month(y) for y in ALL[name](late)]; o = pd.DataFrame({"net": x, "stress": z}); o.index.name = "month"; o.to_csv(OUT / f"{'late' if late else 'design'}_{name}.csv"); return o


def scales():
    return pd.Series({k: 1 / (pd.read_csv(OUT / f"design_{k}.csv").net.std() * 12 ** .5) for k in ALL})


def combine(names, col, k):
    """Equal weight on every live sleeve, each at its design volatility, sized to 10% if they were unrelated."""
    m = pd.date_range("2013-01-01", "2024-12-31", freq="ME"); X = pd.DataFrame({n: pd.read_csv(OUT / f"late_{n}.csv", index_col=0, parse_dates=True)[col].reindex(m) * k[n] for n in names})
    live = pd.DataFrame({n: m >= pd.Timestamp("2023-01-01" if n in COIN else "2013-01-01") for n in names}, index=m); X = X.fillna(0.0).where(live)
    return X, .10 * X.sum(axis=1) / live.sum(axis=1) ** .5


def factors(m):
    t = mod("tether").factors(m).fillna(0.0); q = lambda s: pd.read_parquet(ROOT / f"data/v2/raw/close/{s}.parquet"); c = q("crsp_2013_2024"); c = c[c.ticker.isin(["IEF", "TLT"])].pivot_table(index="date", columns="ticker", values="ret")
    b = np.expm1(np.log1p(c.fillna(0.0)).groupby(c.index + ME(0)).sum()).reindex(m).fillna(0.0)
    from netspec.edge import perp
    btc = perp.load(2020, 2024)["S"]["BTCUSDT"].resample("ME").last().pct_change(); btc.index = btc.index.normalize()
    return t.join(b).assign(BTC=btc.reindex(m).fillna(0.0))


def stats(x, F):
    a, t, _ = bt.alpha(x, F.loc[x.index].loc[:, lambda f: f.std() > 0], 6); e = x.cumsum()
    return dict(n=len(x), sr=bt.sharpe(x, 12), sr_lo=rt.lo_sharpe(x), ann=x.mean() * 12, vol=x.std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), pos=(x > 0).mean(), alpha=a * 12, t=t)


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def test():
    k, F = scales(), factors(pd.date_range("2013-01-01", "2024-12-31", freq="ME")); n = {q: len(pd.read_csv(OUT / f"late_{q}.csv")) for q in ALL}; print("months stored", n)
    assert min(v for q, v in n.items() if q not in COIN) >= 140 and min(n[q] for q in COIN) == 24, "data problem: stop before the run is used"
    os.close(os.open(OUT / "test.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # one run only
    X, P = combine(list(ALL), "net", k); _, Z = combine(list(ALL), "stress", k); _, N = combine(list(FRESH), "net", k); _, NZ = combine(list(FRESH), "stress", k); _, O = combine(list(READ), "net", k)
    R = {"PORTFOLIO": stats(P, F), "stress": stats(Z, F), "2013-2018": stats(P[:"2018"], F), "2019-2024": stats(P["2019":], F), "FRESH only": stats(N, F), "FRESH stress": stats(NZ, F), "READ only": stats(O, F)}
    print(pd.DataFrame(R).T.astype(float).round(3).to_string()); print("net % by year", (P.groupby(P.index.year).sum() * 100).round(1).to_dict())
    print("sleeves, Sharpe:", {q: round(bt.sharpe(X[q].dropna(), 12), 2) for q in X}, "mean correlation", round(X.corr().to_numpy()[np.triu_indices(X.shape[1], 1)].mean(), 3))
    d = mod("tether").dsr(P, 66); print("Deflated Sharpe (66) %.3f" % d); r = R["PORTFOLIO"]
    bar = {"Sharpe >= 1": r["sr"] >= 1, "Lo >= 1": r["sr_lo"] >= 1, "alpha t >= 2": r["t"] >= 2, "halves > 0": min(R["2013-2018"]["ann"], R["2019-2024"]["ann"]) > 0, "stress > 0": R["stress"]["ann"] > 0, "DSR >= 0.95": d >= .95,
           "FRESH return > 0": R["FRESH only"]["ann"] > 0, "FRESH Sharpe >= 0.5": R["FRESH only"]["sr"] >= .5}
    bar = {q: bool(v) for q, v in bar.items()}; print(bar, "PASS" if all(bar.values()) else "FAIL"); X.assign(portfolio=P, fresh=N).to_csv(OUT / "test_monthly.csv"); log({"mode": "test", "results": R, "dsr": d, "bar": bar, "scales": k.to_dict()})


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(); sys.exit()
    for n in sys.argv[2:] or ALL:
        o = build(n, sys.argv[1] == "late")
        print(n, "months", len(o), "from", o.index[0].date(), "to", o.index[-1].date(), "empty", int((o.net == 0).sum()), *([] if sys.argv[1] == "late" else ["Sharpe %.2f stress %.2f vol %.4f" % (bt.sharpe(o.net, 12), bt.sharpe(o.stress, 12), o.net.std() * 12 ** .5)]), flush=True)
