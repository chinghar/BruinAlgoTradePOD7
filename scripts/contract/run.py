"""Three contract-bound gaps, one third of capital each. `test`: once on 2013-2024. Rules: reports_contract/PREREG.md."""
import hashlib, importlib.util, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import bt, cef, data, perp, ratchet as rt, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_contract"
ME = pd.offsets.MonthEnd
CODE = ["reports_contract/PREREG.md", "scripts/contract/run.py", "scripts/tether/run.py"] + [f"src/netspec/edge/{c}.py" for c in ("cef", "onsager", "ratchet", "perp")]
sp = importlib.util.spec_from_file_location("tether_run", ROOT / "scripts/tether/run.py"); tether = importlib.util.module_from_spec(sp); sp.loader.exec_module(tether)


def funds(a, b):
    return tether.funds(None, None, a, b)


def spacs(a, b):
    M = rt.load(pd.Timestamp(b).year); H = rt.holdings(M)
    return [rt.backtest(M, H, a, b, m).net for m in (1.0, 2.0)]


def coins(a, b):
    M = perp.load(2020, pd.Timestamp(b).year); P = perp.panel(M); f = perp.forecast(P, None)
    T = json.load(open(ROOT / "reports_perp/frozen.json"))["PLAIN"]["T"]
    o = [perp.backtest(P, f, T, max(a, "2020-01-01"), b, m).net for m in (1.0, 2.0)]
    btc = M["S"]["BTCUSDT"].resample("ME").last().pct_change()
    return [x.groupby(x.index + pd.Timedelta(0) + ME(0)).sum().rename_axis(None) for x in (y.set_axis(y.index.normalize()) for y in o)] + [btc]


def sleeves(a, b):
    with ProcessPoolExecutor(3) as ex:
        r = {k: ex.submit(f, a, b) for k, f in dict(funds=funds, spacs=spacs, coins=coins).items()}
        r = {k: x.result() for k, x in r.items()}
    m = pd.date_range(a, b, freq="ME")
    R, Z = [pd.DataFrame({k: x[i].groupby(level=0).sum() for k, x in r.items()}).reindex(m).fillna(0.0) for i in (0, 1)]
    return R, Z, r["coins"][2].reindex(m).fillna(0.0)


def stats(x, btc):
    F = tether.factors(x.index).fillna(0.0).assign(BTC=btc.reindex(x.index))
    a, t, _ = bt.alpha(x, F, 6); e = x.cumsum()
    return dict(n=len(x), sr=bt.sharpe(x, 12), sr_lo=rt.lo_sharpe(x), ann=x.mean() * 12, vol=x.std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), pos=(x > 0).mean(), alpha=a * 12, t=t)


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def test():
    a, b = "2013-01-01", "2024-12-31"
    last = {k: json.loads(open(ROOT / f"reports_{k}/trials.jsonl").readlines()[-1])["sha256"][f"src/netspec/edge/{k}.py"] for k in ("perp", "ratchet")}
    for k, h in last.items():
        assert h == hashlib.sha256((ROOT / f"src/netspec/edge/{k}.py").read_bytes()).hexdigest(), f"{k} code changed since its own run"
    lock = OUT / "test_2013_2024.lock"
    assert not lock.exists(), "already used"
    R, Z, btc = sleeves(a, b)
    assert len(R) == 144 and (R.coins["2021":] != 0).mean() > 0.7 and (R.funds != 0).sum() > 135, "data problem: stop before the run is used"
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    P, S = R.mean(axis=1), Z.mean(axis=1)
    rows = {"PORTFOLIO": stats(P, btc), "stress": stats(S, btc), "2013-2018": stats(P[:"2018"], btc), "2019-2024": stats(P["2019":], btc), "CLEAN coins 2023-2024": stats(R.coins["2023":], btc),
            "CLEAN stress": stats(Z.coins["2023":], btc), "funds": stats(R.funds, btc), "spacs": stats(R.spacs, btc), "coins 2020-2022": stats(R.coins["2020":"2022"], btc), "no coins": stats(R[["funds", "spacs"]].sum(axis=1) / 3, btc)}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("correlations funds-spacs, funds-coins, spacs-coins (2020 on)", R["2020":].corr().round(2).to_numpy()[np.triu_indices(3, 1)].tolist())
    print("net % by year", (P.groupby(P.index.year).sum() * 100).round(1).to_dict()); print("coins % by half year from 2023", (R.coins["2023":].groupby([R["2023":].index.year, R["2023":].index.month > 6]).sum() * 100).round(1).tolist())
    r, c, d = rows["PORTFOLIO"], rows["CLEAN coins 2023-2024"], tether.dsr(P, 50); print("Deflated Sharpe (50): %.3f" % d)
    bar = {"Sharpe >= 1": r["sr"] >= 1, "Lo >= 1": r["sr_lo"] >= 1, "alpha t >= 2": r["t"] >= 2, "halves > 0": min(rows["2013-2018"]["ann"], rows["2019-2024"]["ann"]) > 0, "stress > 0": rows["stress"]["ann"] > 0,
           "DSR >= 0.95": d >= .95, "CLEAN Sharpe >= 1": c["sr"] >= 1, "CLEAN Lo >= 1": c["sr_lo"] >= 1, "CLEAN stress > 0": rows["CLEAN stress"]["ann"] > 0}
    bar = {k: bool(v) for k, v in bar.items()}
    print(bar, "PASS" if all(bar.values()) else "FAIL")
    R.assign(portfolio=P).to_csv(OUT / "test_monthly.csv")
    log({"mode": "test", "results": rows, "dsr": d, "bar": bar})


def funds_2025():
    from netspec.edge import onsager as on
    p = json.load(open(ROOT / "reports_cef/onsager_params.json"))["M"]["FULL"]
    S = on.states("2026-12-31", "M", "2024-05-31")  # fund months of 2025-2026 were already seen
    f = lambda **k: on.backtest(S, p["coef"], p["H"], "2025-01-01", "2026-12-31", 12, scale=p["scale"], **k).set_index("entry").net
    return [x.set_axis(x.index + ME(0)) for x in (f(), f(mult=1.5, borrow=.06))]


def check():
    """The 2025 check, run on the user's override. It cannot turn the FAIL of `test` into a PASS."""
    for k in ("perp", "ratchet"):
        h = json.loads(open(ROOT / f"reports_{k}/trials.jsonl").readlines()[-1])["sha256"][f"src/netspec/edge/{k}.py"]
        now = hashlib.sha256((ROOT / f"src/netspec/edge/{k}.py").read_bytes()).hexdigest()
        print(k, "code unchanged since its own run:", h == now)
    lock = OUT / "check_2025.lock"
    assert not lock.exists(), "already used"
    with ProcessPoolExecutor(3) as ex:
        a, b, c = ex.submit(funds_2025), ex.submit(spacs, "2025-01-01", "2025-12-31"), ex.submit(coins, "2020-01-01", "2025-12-31")
        F, S, C = a.result(), b.result(), c.result()
    m, y = pd.date_range("2025-01-01", "2025-12-31", freq="ME"), pd.date_range("2023-01-01", "2025-12-31", freq="ME")
    assert F[0].reindex(m).notna().all() and S[0].reindex(m).notna().all() and C[0].index.max() == m[-1], "data problem: stop before the run is used"
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    R, Z = [pd.DataFrame({"funds": F[i], "spacs": S[i], "coins": C[i]}).reindex(m).fillna(0.0) for i in (0, 1)]
    clean = [pd.DataFrame({"spacs": S[i], "coins": C[i]}).reindex(y).fillna(0.0).mean(axis=1) for i in (0, 1)]
    q = lambda x: dict(n=len(x), sr=bt.sharpe(x, 12) if x.std() > 0 else np.nan, ret=x.sum(), vol=x.std() * 12 ** .5, maxdd=(x.cumsum() - x.cumsum().cummax().clip(lower=0)).min(), worst=x.min(), pos=(x > 0).mean())
    P = R.mean(axis=1)
    rows = {"PORTFOLIO 2025": q(P), "stress 2025": q(Z.mean(axis=1)), "funds (seen)": q(R.funds), "spacs (new)": q(R.spacs), "coins (new)": q(R.coins), "CLEAN 2023-2025": q(clean[0]), "CLEAN stress": q(clean[1])}
    print(pd.DataFrame(rows).T.astype(float).round(4).to_string()); print((R.assign(portfolio=P) * 100).round(2).T.to_string())
    r = rows["PORTFOLIO 2025"]
    bar = {"return > 0": bool(r["ret"] > 0), "Sharpe >= 0.5": bool(r["sr"] >= .5), "CLEAN Sharpe >= 1": bool(rows["CLEAN 2023-2025"]["sr"] >= 1)}
    print(bar, "MET" if all(bar.values()) else "NOT MET", "| the portfolio stays a FAIL either way")
    R.assign(portfolio=P).to_csv(OUT / "check_2025_monthly.csv")
    log({"mode": "check_2025", "override": True, "results": rows, "bar": bar})


if __name__ == "__main__":
    {"test": test, "check": check}[sys.argv[1]]()
