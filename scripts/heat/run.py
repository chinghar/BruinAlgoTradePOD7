"""PREREG.md run. `cal` = 1998-2012 tau grid; `test TAU` = 2013-2024 with the calibrated tau."""
import hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import bt, heat, ibes, panel, stocks

LOG = heat.seal.ROOT / "reports_heat" / "trials.jsonl"
CACHE = heat.seal.ROOT / "data" / "v2" / "edge" / "heat_inputs.pkl"  # delete to rebuild
FAC = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]
F = stocks.factors_monthly()


def perf(S, X, a, b, bps=10, extra=None):
    w = stocks.book(S, X["elig"] & S.notna(), 0.2, np.sqrt(X["me"]))
    o = bt.run(w, X["ret"], bps)
    o["net"] -= 0.0025 / 12
    o = o[(o.index >= a) & (o.index <= b)]
    f = F[FAC].reindex(o.index)
    if extra is not None:
        f = f.assign(base=extra)
    al, t, be = bt.alpha(o["net"], f, 6)
    eq = (1 + o["net"]).cumprod()
    return dict(n=len(o), sr_gross=bt.sharpe(o["gross"], 12), sr_net=bt.sharpe(o["net"], 12), ann=o["net"].mean() * 12,
                vol=o["net"].std() * 12 ** .5, maxdd=(eq / eq.cummax().clip(lower=1) - 1).min(), to=o["turnover"].mean(), alpha=al * 12, t=t), o["net"]


def main():
    mode = sys.argv[1]
    if not CACHE.exists():
        pd.to_pickle(heat.inputs(panel.load("late"), ibes.load("statsum", 1997, 2024), ibes.load("actu", 1997, 2024)), CACHE)
    X = pd.read_pickle(CACHE)
    a, b = ("1998-01-01", "2012-12-31") if mode == "cal" else ("2013-01-01", "2024-12-31")
    taus = [.25, .5, 1., 2., 4.] if mode == "cal" else [float(sys.argv[2])]
    start = pd.Timestamp(a) - pd.offsets.MonthEnd(1) if mode == "test" else pd.Timestamp("1998-01-01")
    if mode == "cal":  # nothing after 2012 is even computed
        X = {k: v[v.index <= b] for k, v in X.items()}
    if mode == "test":  # keep 2 months of history for turnover; signals are already point in time
        X = {k: v[v.index >= start - pd.DateOffset(months=2)] for k, v in X.items()}
    keep = X["elig"].any()  # never-eligible stocks are never held
    X = {k: v.loc[:, keep] for k, v in X.items()}
    S, diag = heat.fields(X, taus, start, n_null=200 if mode == "test" else 0)
    base = X["sue"].loc[start:].reindex(X["sue"].index)
    rows, nets = {}, {}
    rows["BASE"], nets["BASE"] = perf(base, X, a, b)
    for k, s in S.items():
        if not k[0].startswith("null"):
            rows[f"{k[0]}_{k[1]}"], nets[f"{k[0]}_{k[1]}"] = perf(s, X, a, b)
            r = perf(s, X, a, b, extra=nets["BASE"])[0]
            rows[f"{k[0]}_{k[1]}"].update(alpha_over_base=r["alpha"], t_over_base=r["t"])
    print(diag.describe().round(2).loc[["mean", "min", "max"]])
    print(pd.DataFrame(rows).T.round(3).to_string())
    res = {"mode": mode, "taus": taus, "results": rows}
    if mode == "test":
        for bps in (0, 20):
            for k in ("heat", "peer"):
                rows[f"{k}_{bps}bps"] = perf(S[(k, taus[0])], X, a, b, bps)[0]
                print(k, bps, "bps", {x: round(v, 3) for x, v in rows[f"{k}_{bps}bps"].items()})
        for k in ("heat", "peer"):
            with ThreadPoolExecutor(4) as ex:
                n = pd.DataFrame(list(ex.map(lambda d: perf(S[(f"null_{k}", d)], X, a, b)[0], range(200))))
            real = rows[f"{k}_{taus[0]}"]
            res[f"null_{k}"] = {m: dict(mean=n[m].mean(), p95=n[m].quantile(.95), pval=(1 + (n[m] >= real[m]).sum()) / 201) for m in ("sr_net", "t")}
            print("null", k, res[f"null_{k}"])
        pd.DataFrame(nets).to_csv(LOG.parent / "test_monthly_net_returns.csv")
    with open(LOG, "a") as fh:
        fh.write(json.dumps({"commit": bt.commit(), "sha256": {f: hashlib.sha256((heat.seal.ROOT / f).read_bytes()).hexdigest() for f in ("reports_heat/PREREG.md", "src/netspec/edge/heat.py", "scripts/heat/run.py")}, **res}, default=float) + "\n")


main()
