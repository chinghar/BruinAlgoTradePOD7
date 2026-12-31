"""`prep` caches daily returns; `cal` = 1998-2012, 5 configurations; `test NAME` = frozen pick on 2013-2024."""
import hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import bt, data, ibes, osc, panel, pead, seal

E = seal.ROOT / "data" / "v2" / "edge"
OUT = seal.ROOT / "reports_heat"


def prep():
    X = pd.read_pickle(E / "heat_inputs.pkl")
    keep = X["elig"].columns[X["elig"].any()]
    def yr(y):
        d = data.crsp_daily(y, y, ["permno", "date", "ret"])
        return d[d["permno"].isin(keep)].drop_duplicates(["permno", "date"]).pivot(index="date", columns="permno", values="ret")
    with ThreadPoolExecutor(4) as ex:
        D = pd.concat(list(ex.map(yr, range(1997, 2025)))).sort_index()
    dl = pd.concat([pd.read_parquet(data.CRSP_DIR / f) for f in panel.DELIST["late"]]).drop_duplicates(["permno", "dlstdt"])
    dl.loc[dl["dlret"].isna() & dl["dlstcd"].between(500, 599), "dlret"] = -0.30  # same rule as panel._delist
    dl = dl[dl["dlret"].notna() & dl["permno"].isin(D.columns) & (dl["dlstdt"] <= D.index[-1])]
    for p, t, r in dl[["permno", "dlstdt", "dlret"]].itertuples(index=False):
        i = min(D.index.searchsorted(t), len(D) - 1)
        x = D.iat[i, D.columns.get_loc(p)]
        D.iat[i, D.columns.get_loc(p)] = (1 + (0 if np.isnan(x) else x)) * (1 + r) - 1
    D.to_pickle(E / "osc_daily.pkl")
    pead.surprises(ibes.load("statsum", 1997, 2024), ibes.load("actu", 1997, 2024), pead.link()).to_pickle(E / "osc_events.pkl")
    print(D.shape, D.index[[0, -1]])


def load(end):
    D, X, m = pd.read_pickle(E / "osc_daily.pkl"), pd.read_pickle(E / "heat_inputs.pkl"), pd.read_pickle(E / "osc_events.pkl")
    D, X = D[D.index <= end], {k: v[v.index <= end] for k, v in X.items()}
    weeks = osc.week_ends(D.index)
    return osc.state(D, X, m[m["kd"] <= end], weeks), osc.weekly_returns(D, weeks), osc.factors_weekly(weeks)


def log(e):
    fs = ["reports_heat/PREREG.md", "src/netspec/edge/osc.py", "scripts/heat/osc_run.py"]
    e = {"commit": bt.commit(), "sha256": {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in fs}, **e}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(S, Z, R, F, a, b):
    rows, nets = {}, {}
    rows["BASE"], nets["BASE"] = osc.perf(S["BASE"], Z, R, F, a, b)
    for k in S:
        if k != "BASE":
            rows[k], nets[k] = osc.perf(S[k], Z, R, F, a, b)
            q = osc.perf(S[k], Z, R, F, a, b, base=nets["BASE"])[0]
            rows[k].update(alpha_over_base=q["alpha"], t_over_base=q["t"])
    return rows, nets


def cal():
    a, b = pd.Timestamp("1998-01-01"), pd.Timestamp("2012-12-31")
    Z, R, F = load(b)
    par, beta = osc.fit(Z, R, a, b)
    print((beta * 1e4).round(1).T.to_string(), "\n", par)
    rows, _ = table(osc.scores(Z, par), Z, R, F, a, b)
    print(pd.DataFrame(rows).T.round(3).to_string())
    json.dump(par, open(OUT / "osc_params.json", "w"), indent=1)
    log({"mode": "osc_cal", "params": par, "results": rows})


def test(name):
    a, b = pd.Timestamp("2013-01-01"), pd.Timestamp("2024-12-31")
    Z, R, F = load(b)
    S = osc.scores(Z, json.load(open(OUT / "osc_params.json")))
    S = {k: S[k] for k in ("BASE", name)}
    rows, nets = table(S, Z, R, F, a, b)
    for bps in (0, 20, 30):
        for k in S:
            rows[f"{k}_{bps}bps"] = osc.perf(S[k], Z, R, F, a, b, bps)[0]
    rows[f"{name}_delay1w"] = osc.perf(S[name].shift(1), Z, R, F, a, b)[0]
    for y in (2013, 2017, 2021):
        for k in S:
            rows[f"{k}_{y}-{y + 3}"] = osc.perf(S[k], Z, R, F, pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 3}-12-31"))[0]
    print(pd.DataFrame(rows).T.round(3).to_string())
    o = pd.DataFrame(nets)
    print((o.groupby(o.index.year).sum() * 100).round(1).T.to_string())
    o.to_csv(OUT / "osc_test_weekly_net_returns.csv")
    log({"mode": "osc_test", "pick": name, "results": rows})


if __name__ == "__main__":
    {"prep": prep, "cal": cal, "test": lambda: test(sys.argv[2])}[sys.argv[1]]()
