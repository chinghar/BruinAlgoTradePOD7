"""The law itself, apart from the trading rule: how the volatility that comes and the volatility that is priced respond to heat, shocks and schedules; the two opposite halves of a volatility change; cooling after a shock.
Usage: physics.py design | test   (test only after run.py test)"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from netspec.edge import quake as q
import run

BINS = {"0-1": (0, 1), "2": (2, 2), "3": (3, 3), "4-5": (4, 5), "6-10": (6, 10), "11-21": (11, 21), "22-42": (22, 42), "43-126": (43, 126), "127-249": (127, 249), "none in 250": (250, 250)}


def reg(y, X, cyc):
    """Least squares, standard errors clustered by expiry cycle."""
    A, y = X.to_numpy(float), y.to_numpy(float); V = np.linalg.inv(A.T @ A); w = V @ (A.T @ y); S = pd.DataFrame(A * (y - A @ w)[:, None]).groupby(cyc.to_numpy()).sum().to_numpy(); return pd.DataFrame({"b": w, "t": w / np.sqrt(np.diag(V @ (S.T @ S) @ V))}, index=X.columns)


def tables(Z):
    c = lambda x: q.centred(x, Z.t); y = c(Z.y.clip(-1, 2)); o = {}
    X = c(pd.DataFrame({"heat 21d": Z.h21, "heat 63d": Z.h63, "heat 252d": Z.h252, "peers' heat 21d": Z.p_h21, "peers' heat 63d": Z.p_h63}).join(q.forces(Z, pd.Series(0., Z.index)).drop(columns="budget")).astype(float))
    o["response"] = pd.concat({"comes": reg(c(Z.rv), X, Z.fri), "priced": reg(c(Z.iv), X, Z.fri), "comes - priced": reg(c(Z.rv - Z.iv), X, Z.fri), "straddle": reg(y, X, Z.fri)}, axis=1)
    G = c(pd.DataFrame({"heat change": Z.h21 - Z.h252, "squares change": Z.s21 - Z.s252}).astype(float)); o["halves"] = pd.concat({"heat alone": reg(y, G[["heat change"]], Z.fri), "squares alone": reg(y, G[["squares change"]], Z.fri), "together": reg(y, G, Z.fri)}, axis=1)
    hot = Z.groupby("t").h252.transform(lambda x: np.floor(x.rank(pct=True, method="first") * 19.999)); like = lambda x: x - x.groupby([Z.t, hot]).transform("mean"); E = pd.DataFrame({"straddle": y, "priced": like(Z.iv), "comes": like(Z.rv), "fri": Z.fri, "bin": "", "hs": Z.hs})
    for b, (i, j) in BINS.items():
        E.loc[Z["last"].between(i, j), "bin"] = b
    m = E.groupby(["bin", "fri"])[["straddle", "priced", "comes"]].mean(); g = m.groupby("bin"); e = g.mean(); e["t"] = e.straddle / g.straddle.std() * g.size() ** .5; e["n"] = E.groupby("bin").size(); o["cooling"] = e.loc[list(BINS)]; return o


if __name__ == "__main__":
    mode = sys.argv[1]; assert mode == "design" or (run.OUT / "test.lock").exists(), "the test has not been run"
    Z = pd.read_parquet(run.KEEP / f"{mode}.parquet"); parts = {"1998-2005": Z.fri.dt.year <= 2005, "2006-2012": Z.fri.dt.year > 2005} if mode == "design" else {"2013-2024": Z.fri.dt.year > 0, "2013-2018": Z.fri.dt.year <= 2018, "2019-2024": Z.fri.dt.year > 2018}; J = {}
    for lab, k in parts.items():
        o = tables(Z[k].reset_index(drop=True)); J[lab] = {n: json.loads(t.to_json(orient="split")) for n, t in o.items()}; print("=====", lab)
        for n, t in o.items():
            print(n); print(t.round(3).to_string())
    json.dump(J, open(run.OUT / f"physics_{mode}.json", "w"), indent=1)
