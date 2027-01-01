"""Creep book (reports_creep/PREREG.md). Usage: run.py design | freeze | pull | test | pullheld | held. `test` and `held` run once, behind a lock."""
import hashlib, json, pathlib, sys, time
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/kick")]
from netspec.edge import bt, creep, ratchet
from run import dsr                                               # scripts/kick/run.py

OUT, RAW, COUNT = ROOT / "reports_creep", ROOT / "data/v2/raw/futures_eu", 1570
SPAN = {"design": ("2009-03-01", "2012-12-31", "2010-12-31"), "test": ("2013-01-01", "2020-12-31", "2016-12-31"), "held": ("2021-01-01", "2023-12-31", "2021-12-31")}
PARTS = {"design": ["design"], "test": ["design", "test"], "held": ["design", "test", "held"]}; FILES = ("reports_creep/PREREG.md", "src/netspec/edge/creep.py", "scripts/creep/run.py"); MAIN, TWICE = .0015, .0030
sha = lambda: {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def pull(name):
    from podseven.data import connect
    assert (OUT / "frozen.sha256").exists(), "freeze first"; a, b, _ = SPAN[name]
    d = pd.read_sql(f"select p.securityid::int id, p.futureid::int fut, p.exchange::int ex, p.closeprice::float8 px, p.volume::float8 vol, p.date, f.expiration from optionm_europe.futures_price p join optionm_europe.futures f on f.futureid=p.futureid and f.securityid=p.securityid and f.exchange=p.exchange where p.securityid in ({creep.STRIP},{creep.INDEX},{creep.BUND}) and p.date between '{a}' and '{b}' and p.closeprice > 0", connect().connection.connection)
    d["date"], d["expiration"] = pd.to_datetime(d.date), pd.to_datetime(d.expiration); d.to_parquet(RAW / f"{name}.parquet"); print(name, len(d), d.date.min().date(), d.date.max().date())


def score(g, tr, c, F, span):
    a, b, cut = span; n = (g - c * tr)[a:b]; m = n.groupby(n.index + pd.offsets.MonthEnd(0)).sum(); al, t, B = bt.alpha(n, F, 10); e = n.cumsum()
    return dict(sr=bt.sharpe(n, 252), sr_month=bt.sharpe(m, 12), sr_lo=ratchet.lo_sharpe(m), alpha=al * 252, t=t, dsr=dsr(m, COUNT), ret=n.mean() * 252, vol=n.std() * 252 ** .5, turn=tr[a:b].mean() * 252, early=n[:cut].mean() * 252, late=n[cut:].iloc[1:].mean() * 252, maxdd=(e - e.cummax()).min()), n


def claims(D, x, span):
    """Next day's (or the day after's) hedged return of the strip on the stored push and the strip's own hedged trend."""
    H = pd.DataFrame({y: D[y] - (D[y].rolling(250, min_periods=120).cov(x) / x.rolling(250, min_periods=120).var()).shift(1) * x for y in creep.YEARS}); own = H.mean(axis=1).rolling(5).sum(); w = creep.push(x); q = slice(*span[:2])
    def f(y, k):
        Z = pd.DataFrame({"y": y.shift(-k), "push": w / w[q].std(), "own": own / own[q].std()})[q].dropna(); A = np.c_[np.ones(len(Z)), Z[["push", "own"]]]; b = np.linalg.lstsq(A, Z.y, rcond=None)[0]; u = A * (Z.y.to_numpy() - A @ b)[:, None]; V = u.T @ u
        for l in range(1, 6): G = u[l:].T @ u[:-l]; V += (1 - l / 6) * (G + G.T)
        Q = np.linalg.inv(A.T @ A); s = np.sqrt(np.diag(Q @ V @ Q)); return dict(push_bp=b[1] * 1e4, push_t=b[1] / s[1], own_bp=b[2] * 1e4, own_t=b[2] / s[2])
    return {"next day": f(H.mean(axis=1), 1), "skip a day": f(H.mean(axis=1), 2)} | {f"year {y}": f(H[y], 1) for y in creep.YEARS}


def main(mode):
    if mode == "freeze":
        (OUT / "frozen.sha256").write_text("".join(f"{h}  {f}\n" for f, h in sha().items())); return print("frozen")
    if mode.startswith("pull"):
        return pull("held" if mode == "pullheld" else "test")
    if mode != "design":
        assert all(h in (OUT / "frozen.sha256").read_text() for h in sha().values()), "files changed since the freeze"; (OUT / f"{mode}.lock").open("x").close()
    D, x, bund = creep.load(pd.concat([pd.read_parquet(RAW / f"{p}.parquet") for p in PARTS[mode]])); F = pd.DataFrame({"index": x, "bund": bund}); span = SPAN[mode]; own = D[list(creep.YEARS)].mean(axis=1).rolling(5).sum()
    B = {"LAW": creep.book(D, x, creep.push(x)), "LAW one close later": creep.book(D, x, creep.push(x), lag=1), "TREND": creep.book(D, x, own), "TREND one close later": creep.book(D, x, own, lag=1), "LAST": creep.book(D, x, x)} | {f"LAW year {y}": creep.book(D, x, creep.push(x), years=(y,)) for y in creep.YEARS}
    R = {k: score(*v, MAIN, F, span) for k, v in B.items()}; R["LAW x2"] = score(*B["LAW"], TWICE, F, span); T = pd.DataFrame({k: v[0] for k, v in R.items()}).T; print(T.round(3).to_string()); n = R["LAW"][1]; print("by year %", (n.groupby(n.index.year).sum() * 100).round(1).to_dict()); print("TREND by year %", (R["TREND"][1].groupby(n.index.year).sum() * 100).round(1).to_dict())
    C = claims(D, x, span); print(pd.DataFrame(C).T.round(2).to_string()); low = lambda k: np.nanmin([T.sr[k], T.sr_lo[k]]); L = T.loc["LAW"]
    bar = {"return > 0": L.ret > 0, "net Sharpe >= 0.5": L.sr >= .5} if mode == "held" else {"net Sharpe >= 1": low("LAW") >= 1, "alpha t >= 2": L.t >= 2, "both halves": min(L.early, L.late) > 0, "doubled costs > 0": T.ret["LAW x2"] > 0, "above TREND and LAST": low("LAW") > max(low("TREND"), low("LAST")), "Deflated Sharpe >= 0.95": L.dsr >= .95, "one close later >= 0.5": T.sr["LAW one close later"] >= .5}
    for k, v in bar.items(): print(f"{k:28s}", bool(v))
    print("PASS" if all(bar.values()) else "FAIL"); pd.DataFrame({k: v[1] for k, v in R.items()}).to_csv(OUT / f"net_{mode}.csv")
    with open(OUT / "trials.jsonl", "a") as fh: fh.write(json.dumps({"mode": mode, "count": COUNT, "time": time.strftime("%Y-%m-%d %H:%M"), "results": T.astype(float).to_dict("index"), "claims": C, "bar": {k: bool(v) for k, v in bar.items()}, "sha256": sha()}, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
