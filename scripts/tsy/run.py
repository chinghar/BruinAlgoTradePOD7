"""`cal`: design 1998-2012. `test`: the frozen FULL book once on 2013-2024. Rules: reports_tsy/PREREG.md."""
import hashlib, json, sys
import pandas as pd
from netspec.edge import bt, onsager as on, seal, string as st

OUT = seal.ROOT / "reports_tsy"
MODELS = {"RAW": ["peer"], "FULL": st.FORCES}


def log(e):
    e["sha256"] = {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in ("reports_tsy/PREREG.md", "src/netspec/edge/string.py", "scripts/tsy/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(S, par, a, b):
    go = lambda m, **k: st.backtest(S, a, b, par[m].get("coef"), par[m].get("T", 1.0), scale=par[m].get("scale"), **k)
    nets, rows = {m: go(m) for m in par}, {}
    for m, o in nets.items():
        z = go(m, mult=2.0, special=.0050) if "scale" in par[m] else st.backtest(S, a, b, par[m].get("coef"), par[m].get("T", 1.0), mult=2.0, special=.0050, scale=o.attrs["scale"])
        rows[m] = {**on.stats(o, 52), "stress_sr": bt.sharpe(z["net"], 52), "stress_ann": z["net"].mean() * 52, "t_over_SORT": on.stats(o, 52, nets["SORT"]["net"])["t"] if m != "SORT" else float("nan")}
    return rows, nets


def cal():
    a, b = "1998-01-01", "2012-12-31"
    S = st.states(1997, 2012, "1997-09-01")
    u = pd.concat([pd.Series(s["u"]) for s in S])
    print("weeks %d, bonds/week %.0f | curve error: sd %.1f bp, median |u| %.1f bp | duration %.1f-%.1f" % (len(S), pd.Series([len(s["u"]) for s in S]).mean(), u.std() * 1e4, u.abs().median() * 1e4, min(s["D"].min() for s in S), max(s["D"].max() for s in S)))
    par = {"SORT": {}}
    for m, f in MODELS.items():
        c, t = st.fit(S, a, b, f)
        par[m] = dict(coef=c, T=st.horizon(S, c, b))
        print(m, {k: (round(float(c[k]), 3), round(float(t[k]), 1)) for k in f}, "T = %.1f weeks" % par[m]["T"])
    rows, nets = table(S, par, a, b)
    for m, o in nets.items(): par[m]["scale"] = o.attrs["scale"]
    print(pd.DataFrame(rows).T.drop(columns="cap_musd").round(3).to_string())
    r, o = rows["FULL"], nets["FULL"]
    print("FULL net by year %", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict())
    go = bool(r["sr_net"] >= 1 and r["t"] >= 2 and r["stress_ann"] > 0 and r["t_over_SORT"] >= 2)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump(par, open(OUT / "frozen.json", "w"), indent=1, default=float)
    log({"mode": "cal", "results": rows, "params": par, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
