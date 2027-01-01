"""Design round 3 (amendment 2): 1999-2012 only."""
import json, sys, os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from netspec.edge import cef, onsager as on
import run

PPY = {"M": 12, "W": 52}
MODELS = {"OWN": ["nav", "rest"], "FULL": cef.FORCES}
A, B = "2002-01-01", "2012-12-31"


def clock(k):
    S = on.states(B, k); rows, par, base = {}, {}, None
    for m, forces in MODELS.items():
        c, t = on.fit(S, "1999-01-01", B, forces)
        H = on.horizon(S, c, B)
        o = on.backtest(S, c, H, A, B, PPY[k])
        par[m] = dict(coef=c, H=H, scale=o.attrs["scale"], t=t)
        rows[f"{m}_{k}"] = on.stats(o, PPY[k])
        if m == "OWN": base = o["net"]
        else: rows[f"{m}_{k}"]["t_over_OWN"] = on.stats(o, PPY[k], base)["t"]
        yr = (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict()
        print(k, m, "H=%.1f" % H, {f: (round(float(c[f]), 4), round(float(t[f]), 1)) for f in forces}, "\n   net %/yr", yr, flush=True)
    return rows, par


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        r = dict(zip("MW", ex.map(clock, "MW")))
    rows = {**r["M"][0], **r["W"][0]}
    print(pd.DataFrame(rows).T.round(3).to_string())
    json.dump({k: v[1] for k, v in r.items()}, open(run.OUT / "onsager_params.json", "w"), indent=1, default=float)
    run.log({"mode": "onsager_cal", "results": rows, "params": {k: v[1] for k, v in r.items()}})
