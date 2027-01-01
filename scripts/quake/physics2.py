"""The four claims about the law on the securities it was never taught on (Europe, US others), second-month straddles. Usage: physics2.py design | repaired   (repaired only after run2.py repaired)"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import run2
from physics import BINS, reg
from netspec.edge import quake as q


def tables(Z):
    Z = Z.reset_index(drop=True); t = Z["T"]; c = lambda x: q.centred(x, t); y = c(Z.y.clip(-1, 2)); o = {}
    X = c(pd.DataFrame({"heat 21d": Z.h21, "heat 63d": Z.h63, "heat 252d": Z.h252, "shock memory": Z.shock.clip(0, 1.5), "fall": -Z.month.clip(-.4, 0), "far": Z.year.abs().clip(0, 1)}).astype(float))
    o["response"] = pd.concat({"comes": reg(c(Z.rv), X, Z.fri), "priced": reg(c(Z.iv), X, Z.fri), "comes - priced": reg(c(Z.rv - Z.iv), X, Z.fri), "straddle": reg(y, X, Z.fri)}, axis=1)
    G = c(pd.DataFrame({"heat change": Z.h21 - Z.h252, "squares change": Z.s21 - Z.s252}).astype(float)); o["halves"] = pd.concat({"heat alone": reg(y, G[["heat change"]], Z.fri), "squares alone": reg(y, G[["squares change"]], Z.fri), "together": reg(y, G, Z.fri)}, axis=1)
    hot = Z.groupby("T").h252.transform(lambda x: np.floor(x.rank(pct=True, method="first") * 9.999)); like = lambda x: x - x.groupby([t, hot]).transform("mean"); E = pd.DataFrame({"straddle": y, "priced": like(Z.iv), "comes": like(Z.rv), "fri": Z.fri, "bin": ""})
    for b, (i, j) in BINS.items():
        E.loc[Z["last"].between(i, j), "bin"] = b
    g = E.groupby(["bin", "fri"])[["straddle", "priced", "comes"]].mean().groupby("bin"); e = g.mean(); e["t"] = e.straddle / g.straddle.std() * g.size() ** .5; e["n"] = E.groupby("bin").size(); o["cooling"] = e.loc[list(BINS)]; return o


if __name__ == "__main__":
    mode = sys.argv[1]; assert mode == "design" or (run2.OUT / f"{mode}2.lock").exists(), "the test has not been run"
    Z = run2.load(mode); a, b, _ = run2.SPAN[mode]; Z = Z[Z.fri.dt.year.between(a, b)]; J = {}
    for lab, k in {"fresh": Z.g > 0, "Europe": Z.g == 1, "others": Z.g == 2}.items():
        o = tables(Z[k]); J[lab] = {n: json.loads(t.to_json(orient="split")) for n, t in o.items()}; print("=====", lab)
        for n, t in o.items():
            print(n); print(t.round(3).to_string())
    json.dump(J, open(run2.OUT / f"physics2_{mode}.json", "w"), indent=1)
