"""Candidate 6. `cal`: design screen 1998-2012. `test`: frozen pick once on 2013-2024."""
import json, os, pickle, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from netspec.edge import bt, cef, seal, volosc as v
import run

C = json.load(open(run.OUT / "frozen.json"))["coefs"]
ARMS = {"DISP": (None, "ALL"), "RAW TOP": (C["RAW"], "TOP"), "RAW SLIP": (C["RAW"], "SLIP"), "FULL TOP": (C["FULL"], "TOP"), "FULL SLIP": (C["FULL"], "SLIP")}


def panel(y0, y1, start):
    f = seal.ROOT / "data/v2/edge" / f"volosc_{y0}_{y1}.pkl"
    if not f.exists():
        pickle.dump(v.panel(y0, y1, start), open(f, "wb"))
    return pickle.load(open(f, "rb"))


def table(S, X, arms, a, b):
    nets = {n: v.modes(S, X, *ARMS[n], a, b) for n in arms}
    rows = {}
    for n, o in nets.items():
        z = v.modes(S, X, *ARMS[n], a, b, 1.0)
        rows[n] = {**cef.stats(o), "stress_sr": bt.sharpe(z["net"], 12), "stress_ann": z["net"].mean() * 12, "held": o["held"].mean(), "capital": o["capital"].mean(), "worst": o["net"].min()}
        if n != "DISP":
            rows[n]["t_over_DISP"] = cef.stats(o, nets["DISP"]["net"])["t"]
    return rows, nets


def cal():
    a, b = "1998-07-01", "2012-12-31"
    S, X = panel(1997, 2012, a), v.index_leg(1997, 2012)
    X = X[X.index >= a]
    print("index cycles %d | long straddle return mean %.3f sd %.2f | half-spread median %.3f" % (len(X), X.y.mean(), X.y.std(), X.hs.median()))
    rows, nets = table(S, X, ARMS, a, b)
    print(pd.DataFrame(rows).T.drop(columns=["to", "funds"]).round(3).to_string())
    pick = max(("FULL TOP", "FULL SLIP"), key=lambda n: rows[n]["sr_net"]); r, o = rows[pick], nets[pick]
    print("pick", pick, "net by year %", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict())
    go = bool(r["sr_net"] >= 1 and r["t"] >= 2 and r["stress_ann"] > 0 and r["t_over_DISP"] >= 2)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump({"pick": pick}, open(run.OUT / "frozen_modes.json", "w"))
    run.log({"mode": "modes_cal", "pick": pick, "results": rows, "continue": go})


if __name__ == "__main__":
    cal()
