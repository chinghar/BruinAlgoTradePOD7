"""FULL_M (own spring + peer network + friction) re-scored after the user relaxed the physics rule. Every year used here had already been seen."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import norm
from netspec.edge import bt, onsager as on, seal

P = json.load(open(seal.ROOT / "reports_cef/onsager_params.json"))["M"]["FULL"]
KEY = ["n", "sr_gross", "sr_net", "ann_net", "maxdd", "alpha", "t", "cap_musd"]
CASES = {"base": {}, "stress (1.5x cost, 6% borrow)": dict(mult=1.5, borrow=.06), "2x cost": dict(mult=2.0), "10% borrow": dict(borrow=.10), "long only": dict(borrow=1e3)}


def era(job):
    d, a, b, start, cases = job
    S = on.states(b, "M", start, lag_days=d)
    return {(c, d): on.backtest(S, P["coef"], P["H"], a, b, 12, scale=P["scale"], **CASES[c]) for c in cases}


if __name__ == "__main__":
    old, new = ("2013-01-01", "2024-12-31", "2012-06-30"), ("2025-01-01", "2026-12-31", "2024-05-31")
    jobs = [(3, *old, list(CASES)), (3, *new, list(CASES))] + [(d, *e, ["base"]) for d in (5, 10) for e in (old, new)]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(era, jobs))
    rows = {}
    for x, y in zip(R[::2], R[1::2]):
        for k in x:
            z = pd.concat([x[k], y[k]])
            tag = k[0] if k[1] == 3 else f"trade on day {k[1]}"
            rows[tag + " | 2013-2026"] = on.stats(z, 12)
            if k == ("base", 3):
                o = z; rows["base | 2013-2024"], rows["base | 2025-2026"] = on.stats(x[k], 12), {"n": len(y[k]), "sr_gross": bt.sharpe(y[k].gross, 12), "sr_net": bt.sharpe(y[k].net, 12), "ann_net": y[k].net.mean() * 12}
    print(pd.DataFrame(rows).T.reindex(columns=KEY).astype(float).round(3).to_string())
    n = o.net; T, s = len(n), n.mean() / n.std()
    print("net % by year", (n.groupby(n.index.year).sum() * 100).round(1).to_dict())
    print("rolling 36 months Sharpe, last / lowest: %.2f / %.2f" % tuple((lambda r: (r.iloc[-1], r.min()))((n.rolling(36).mean() / n.rolling(36).std() * 12 ** .5).dropna())))
    for N in (30, 100):
        e = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / N) + np.euler_gamma * norm.ppf(1 - 1 / N / np.e)) / np.sqrt(T - 1)
        print(f"Deflated Sharpe 2013-2026, {N} strategies: {norm.cdf((s - e) * np.sqrt(T - 1) / np.sqrt(1 - n.skew() * s + (n.kurt() + 2) / 4 * s * s)):.3f}")
