"""Candidate 9. `cal`: design screen 1998-2012. `test`: FULL once on 2013-2024."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from netspec.edge import bt, cef, data, volosc as v
import run

USE = {"OWN": [0, 1], "FULL": [0, 1, 2, 3]}


def market(o):
    f = data.kf("F-F_Research_Data_5_Factors_2x3_daily")
    c = np.log1p(f["Mkt-RF"] + f["RF"]).cumsum()
    return o.assign(univ=np.expm1(c.reindex(o.index, method="ffill").to_numpy() - c.reindex(o.entry, method="ffill").to_numpy()))


def stats(o, base=None):
    """The market is already a factor, so the universe column is left out of the regression."""
    f = cef.factors(market(o)).drop(columns="CEF")
    a, t, be = bt.alpha(o["net"], f if base is None else f.assign(base=base), 6)
    e = o["net"].cumsum()
    return dict(n=len(o), sr_gross=bt.sharpe(o["gross"], 12), sr_net=bt.sharpe(o["net"], 12), ann_net=o["net"].mean() * 12, vol=o["net"].std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(),
                worst=o["net"].min(), alpha=a * 12, t=t, w=o["w"].mean(), flat=(o["w"] == 0).mean(), beta=np.polyfit(cef.factors(market(o))["Mkt-RF"], o["net"], 1)[0])


def table(X, Z, par, a, b):
    nets, rows = {}, {}
    for m in ("CONST", "OWN", "FULL"):
        p = par.get(m); be, use, mean = (np.array(p["be"]), USE[m], p.get("mean")) if p else (None, None, None)
        o = nets[m] = v.collective(X, Z, be, use, a, b, mean=mean)
        z = v.collective(X, Z, be, use, a, b, 1.0, 2.0, mean=o.attrs["mean"])
        rows[m] = {**stats(o), "stress_sr": bt.sharpe(z["net"], 12), "stress_ann": z["net"].mean() * 12, "t_over_CONST": stats(o, nets["CONST"]["net"])["t"] if m != "CONST" else np.nan}
    return rows, nets


def cal():
    a, b = "1998-07-01", "2012-12-31"
    Z, X = v.relaxation(1997, 2012, a), v.index_leg(1997, 2012)
    par = {}
    for m, use in USE.items():
        be, t, r2 = v.fit_relaxation(Z, b, use)
        par[m] = {"be": be.tolist()}
        e = [z["u"] + be[0] + z["f"][use] @ be[1:] for z in Z.values()]; r = [z["real"] for z in Z.values()]
        print(m, dict(zip(["c0"] + [v.OSC[i] for i in use], zip(be.round(3), t.round(1)))), "stock R2 %.3f | index vol forecast corr %.3f, bias %.3f" % (r2, np.corrcoef(e, r)[0, 1], np.mean(np.subtract(r, e))))
    rows, nets = table(X, Z, par, a, b)
    for m in par: par[m]["mean"] = nets[m].attrs["mean"]
    print(pd.DataFrame(rows).T.round(3).to_string())
    r, o = rows["FULL"], nets["FULL"]
    print("FULL net by year %", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict())
    go = bool(r["sr_net"] >= 1 and r["t"] >= 2 and r["stress_ann"] > 0 and r["t_over_CONST"] >= 2)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump(par, open(run.OUT / "frozen_collective.json", "w"), indent=1)
    run.log({"mode": "collective_cal", "results": rows, "params": par, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
