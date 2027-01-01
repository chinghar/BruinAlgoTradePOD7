"""One run on 2025-2026 (reports_cef/PREREG.md, amendment 3). OWN_M is judged, FULL_M and the RAW sort are reported beside it."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from netspec.edge import bt, cef, onsager as on, seal
import run

A, B = "2025-01-01", "2026-12-31"
P = json.load(open(seal.ROOT / "reports_cef/onsager_params.json"))["M"]
RAW = json.load(open(seal.ROOT / "reports_cef/coefs.json"))["RAW"]

if __name__ == "__main__":
    lock = run.OUT / "final_2025_2026.lock"
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # one run only
    S = on.states(B, "M", "2024-05-31")
    go = lambda m, **k: on.backtest(S, P[m]["coef"], P[m]["H"], A, B, 12, scale=P[m]["scale"], **k)
    q = cef.backtest({s["signal"]: {**s, "vol": s["sd"]} for s in S}, RAW, "Q0.2", A, B)
    nets = {"OWN_M": go("OWN"), "FULL_M": go("FULL"), "OWN_M stress": go("OWN", mult=1.5, borrow=.06), "RAW sort": q}
    rows = {}
    for n, o in nets.items():
        eq = o["net"].cumsum()
        rows[n] = dict(n=len(o), sr_gross=bt.sharpe(o["gross"], 12), sr_net=bt.sharpe(o["net"], 12), ann_net=o["net"].mean() * 12, vol=o["net"].std() * 12 ** .5,
                       maxdd=(eq - eq.cummax().clip(lower=0)).min(), cost_yr=o["cost"].mean() * 12, pos=(o["net"] > 0).mean(), corr_univ=o["net"].corr(o["univ"]), funds=o["n"].mean())
    print(pd.DataFrame(rows).T.round(3).to_string())
    o = nets["OWN_M"]
    print((o[["net"]].assign(FULL=nets["FULL_M"]["net"], univ=o["univ"]) * 100).round(2).T.to_string())
    print("by year %:", (o["net"].groupby(o.index.year).sum() * 100).round(2).to_dict())
    r = rows["OWN_M"]; bar = {"net > 0": bool(r["ann_net"] > 0), "net Sharpe >= 0.5": bool(r["sr_net"] >= .5)}
    print(bar, "PASS" if all(bar.values()) else "FAIL")
    o.to_csv(run.OUT / "final_monthly.csv")
    run.log({"mode": "final_2025_2026", "pick": "OWN_M", "results": rows, "bar": bar})
