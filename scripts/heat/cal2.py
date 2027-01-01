"""PREREG.md amendment 1: calibration round 2, 1998-2012 only."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import bt, heat, ibes, panel, pead, stocks

ROOT, END = heat.seal.ROOT, pd.Timestamp("2012-12-31")
FAC = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]
CHI = {"flat": lambda l: np.ones_like(l), "gap": lambda l: l, "sat1": lambda l: 1 - np.exp(-l), "sat3": lambda l: 1 - np.exp(-3 * l)}


def rev3(R, P):
    """E14's REV3: 3-month sum of same-fiscal-year changes in the FY1 consensus / price 3 months ago."""
    s = ibes.load("statsum", 1997, 2024)
    f = s[s["fpi"] == "1"].merge(pead.link(), on="ticker")
    f = f[(f["statpers"] >= f["sdate"]) & (f["statpers"] <= f["edate"])]
    f["month"] = f["statpers"] + pd.offsets.MonthEnd(0)
    f = f.sort_values("statpers").groupby(["permno", "month"]).last().reset_index().sort_values(["permno", "month"])
    g = f.groupby("permno")
    same = (f["fpedats"] == g["fpedats"].shift(1)) & (f["month"] - g["month"].shift(1) <= pd.Timedelta(days=31))
    f["d"] = np.where(same, f["meanest"] - g["meanest"].shift(1), 0.0)
    D = f.pivot(index="month", columns="permno", values="d").reindex(index=R.index, columns=R.columns)
    return (D.fillna(0).rolling(3).sum() / P.shift(3)).where(D.notna())


def prepare(end=END):
    X = {k: v[v.index <= end] for k, v in pd.read_pickle(ROOT / "data/v2/edge/heat_inputs.pkl").items()}
    p = panel.load("late")
    X["vol"] = stocks.wide(p, "vold").reindex_like(X["ret"]).rolling(12, min_periods=6).mean()
    X["rev"] = rev3(X["ret"], X["prc"])
    keep = X["elig"].any()
    return {k: v.loc[:, keep] for k, v in X.items()}


def sources(X):
    rk = lambda S: S.where(X["elig"]).rank(axis=1, pct=True) - 0.5
    a, b = rk(X["sue"]), rk(X["rev"])
    return {"sue": a, "sue+rev": ((a + b) / 2).where(a.notna() & b.notna())}


def signals(X, start, chis=CHI, net=None):
    tnic, ccm, prm = net or heat.load_network()
    src, idx = sources(X), X["ret"].index

    def one(t):
        nodes = X["elig"].columns[X["elig"].loc[t]].to_numpy()
        lam, V = heat.eig(heat.weights(nodes, t, tnic, ccm, prm))
        out = {}
        for k, S in src.items():
            s = S.loc[t, nodes].to_numpy()
            c = V.T @ np.nan_to_num(s)
            for h, chi in chis.items():
                out[(k, h)] = pd.Series(np.where(np.isfinite(s), V @ (chi(lam) * c), np.nan), index=nodes)
        return t, out

    with ThreadPoolExecutor(3) as ex:
        res = dict(ex.map(one, idx[idx >= start]))
    return {k: pd.DataFrame({t: o[k] for t, o in res.items()}).T.reindex(index=idx, columns=X["ret"].columns)
            for k in next(iter(res.values()))}


def perf(S, X, wt, a, b, F, bps=10, base=None):
    w = np.sqrt(X["me"]) / (X["vol"] if wt == "invvol" else 1)
    o = bt.run(stocks.book(S, X["elig"] & S.notna() & w.notna(), 0.2, w), X["ret"], bps)
    o["net"] -= 0.0025 / 12
    o = o[(o.index >= a) & (o.index <= b)]
    f = F[FAC].reindex(o.index)
    al, t, _ = bt.alpha(o["net"], f if base is None else f.assign(base=base), 6)
    eq = (1 + o["net"]).cumprod()
    return dict(n=len(o), sr_gross=bt.sharpe(o["gross"], 12), sr_net=bt.sharpe(o["net"], 12), ann=o["net"].mean() * 12, vol=o["net"].std() * 12 ** .5,
                maxdd=(eq / eq.cummax().clip(lower=1) - 1).min(), to=o["turnover"].mean(), alpha=al * 12, t=t), o["net"]


if __name__ == "__main__":
    X, F, rows = prepare(), stocks.factors_monthly(), []
    S = signals(X, pd.Timestamp("1998-01-01"))
    for src in ("sue", "sue+rev"):
        for wt in ("sqrtme", "invvol"):
            base = None
            for h in CHI:
                r, net = perf(S[(src, h)], X, wt, "1998-01-01", END, F)
                if h == "flat":
                    base = net
                else:
                    q = perf(S[(src, h)], X, wt, "1998-01-01", END, F, base=base)[0]
                    r.update(alpha_over_base=q["alpha"], t_over_base=q["t"])
                rows.append(dict(src=src, wt=wt, chi=h, **r))
    d = pd.DataFrame(rows)
    print(d.round(3).to_string(index=False))
    with open(ROOT / "reports_heat/trials.jsonl", "a") as fh:
        fh.write(json.dumps({"commit": bt.commit(), "mode": "cal2", "results": rows}, default=float) + "\n")
