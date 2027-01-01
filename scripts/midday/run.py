"""Peer gaps inside the day. Rules: reports_midday/PREREG.md"""
import hashlib, json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "close"))
from netspec.edge import bt, data, midday as m, seal
from run import stats

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_midday"


def factors(P):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).drop(columns="RF").fillna(0.0).rename(columns=str.strip)
    return k.assign(LAST=P["y"].where(P["ok"]).mean(axis=1)).dropna()


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_midday/PREREG.md", "src/netspec/edge/midday.py", "scripts/midday/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


if __name__ == "__main__":
    t0 = time.time(); P = m.panel(m.load(2004, 2012)); assert P["days"][-1].year <= 2012
    n = P["ok"].sum(axis=1); print("stocks per day", n.groupby(P["days"].year).mean().round(0).to_dict(), "13:00 spread bps", round(float(np.nanmedian(P["hs"].where(P["ok"]))) * 2e4, 1), "afternoon vol bps", round(float(np.nanmedian(P["ys"].where(P["ok"]))) * 1e4), "sec", round(time.time() - t0))
    F, R = factors(P), {}
    for name, net in (("FULL", True), ("OWN", False)):
        V = m.features(P, net); f, B = m.fit(P, V, 2006); print(name, "coefficients", {k: np.round(B[k], 3).tolist() for k in (2006, 2012)}, "forecast sd bps", round(np.nanstd(f) * 1e4, 1), "sec", round(time.time() - t0), flush=True)
        o = m.backtest(P, V, f, "2006-01-01", "2012-12-31"); R[name] = stats(o, F, "2009-12-31"); R[name + " x2 cost"] = stats(m.backtest(P, V, f, "2006-01-01", "2012-12-31", 2.0), F, "2009-12-31")
        x = o.net / (o.net.std() * 252 ** .5) * 10; print(name, "net % by year at 10% vol", x.groupby(x.index.year).sum().round(1).to_dict(), "sec", round(time.time() - t0), flush=True)
    T = pd.DataFrame(R).T; print(T.astype(float).round(3).to_string()); r = T.loc["FULL"]
    ok = {"net Sharpe >= 1": bool(r.sr >= 1), "alpha t >= 2": bool(r.t >= 2), "both halves": bool(min(r.early, r.late) > 0)}
    print(ok, "GO ON" if all(ok.values()) else "STOP BAR"); log({"mode": "design", "results": R, "bar": ok})
