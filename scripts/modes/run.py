"""Inertia of network modes. `cal`: July 2020 - 2022. Rules: reports_modes/PREREG.md."""
import hashlib, importlib.util, json, sys
import pandas as pd
from netspec.edge import coins as c, modes, perp, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_modes"
CODE = ["reports_modes/PREREG.md", "scripts/modes/run.py", "scripts/pressure/run.py"] + [f"src/netspec/edge/{k}.py" for k in ("modes", "coins", "perp")]
sp = importlib.util.spec_from_file_location("pr", ROOT / "scripts/pressure/run.py"); pr = importlib.util.module_from_spec(sp); sp.loader.exec_module(pr)


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(M, P, a, b):
    A, B = c.factors(P); O = {}
    for k, n in (("PLAIN", 1), ("FULL", 3)):
        w = modes.targets(M, P, n)
        O[k], O[k + " stress"] = modes.backtest(P, w, a, b), modes.backtest(P, w, a, b, 2.0)
    R = {k: pr.stats(o, A, B, O["PLAIN" + k[4:]] if k.startswith("FULL") else None) for k, o in O.items()}
    print(pd.DataFrame(R).T.astype(float).round(3).to_string())
    for k in ("FULL", "PLAIN"):
        print(k, "net % by quarter", (O[k].net.groupby(pd.PeriodIndex(O[k].index, freq="Q")).sum() * 100).round(1).tolist())
    return O, R


def cal():
    M = perp.load(2020, 2022); P, _ = c.panel(M)
    O, R = table(M, P, "2020-07-01", "2022-12-30"); r = R["FULL"]
    print("Bitcoin Sharpe same days %.2f" % (lambda x: x.mean() / x.std() * 365 ** .5)(P[(P.coin == "BTCUSDT") & (P.t >= "2020-07-01")].set_index("t").ret.dropna()))
    go = bool(min(r["sr"], r["sr_hac"]) >= 1 and (r["tA"] >= 2 or r["sr"] >= 1.5) and R["FULL stress"]["ann"] > 0)
    print("STOP BAR:", "continue" if go else "DROP")
    log({"mode": "cal", "results": R, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
