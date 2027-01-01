"""`cal`: design, 1998-2012. `test`: the frozen pick once on 2013-2024. Rules: reports_vol/PREREG.md."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from netspec.edge import bt, cef, seal, volosc as v

OUT = seal.ROOT / "reports_vol"
MODELS = {"RAW": ["nav"], "OWN": ["nav", "rest"], "FULL": cef.FORCES}


def log(e):
    e["sha256"] = {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in ("reports_vol/PREREG.md", "src/netspec/edge/volosc.py", "scripts/vol/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(S, C, books, a, b):
    rows, nets = {}, {}
    for k in books:
        for m, c in C.items():
            o = nets[m, k] = v.backtest(S, c, k, a, b)
            z = v.backtest(S, c, k, a, b, 1.0)
            rows[f"{m} {k}"] = {**cef.stats(o), "stress_sr": bt.sharpe(z["net"], 12), "stress_ann": z["net"].mean() * 12, "held": o["held"].mean(), "capital": o["capital"].mean()}
        for m in ("OWN", "FULL"):
            rows[f"{m} {k}"]["t_over_RAW"] = cef.stats(nets[m, k], nets["RAW", k]["net"])["t"]
        rows[f"FULL {k}"]["t_over_OWN"] = cef.stats(nets["FULL", k], nets["OWN", k]["net"])["t"]
    return rows, nets


def cal():
    a, b = "1998-07-01", "2012-12-31"
    S = v.panel(1997, 2012)
    y = pd.concat([s["y"] for s in S.values()]); h = pd.concat([s["hs"] for s in S.values()])
    print("cycles %d, names/cycle %.0f, with peers %.2f | straddle return mean %.3f median %.3f sd %.2f | half-spread median %.3f" % (
        len(S), np.mean([len(s["x"]) for s in S.values()]), np.mean([(s["P"].sum(1) > 0).mean() for s in S.values()]), y.mean(), y.median(), y.std(), h.median()))
    C = {}
    for m, f in MODELS.items():
        C[m], t = v.fit(S, a, b, f)
        print(m, {k: (round(float(C[m][k]), 3), round(float(t[k]), 1)) for k in f})
    rows, nets = table(S, C, ["Q0.2", "SLIP"], a, b)
    print(pd.DataFrame(rows).T.round(3).to_string())
    pick = max(("Q0.2", "SLIP"), key=lambda k: rows[f"FULL {k}"]["sr_net"]); r = rows[f"FULL {pick}"]; o = nets["FULL", pick]
    print("pick", pick, "net by year %", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict())
    go = bool(r["sr_net"] >= 1 and r["t"] >= 2 and r["stress_ann"] > 0)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump({"pick": pick, "coefs": C}, open(OUT / "frozen.json", "w"), indent=1, default=float)
    log({"mode": "cal", "pick": pick, "results": rows, "coefs": C, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
