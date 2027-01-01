"""The frozen Onsager pick (FULL, monthly) on 2013-2024. Rules: reports_cef/PREREG.md, amendment 2 and freeze 2."""
import json, os, pickle, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from netspec.edge import cef, onsager as on, seal
import run

A, M1, B, D = "2013-01-01", "2018-12-31", "2024-12-31", "2012-12-31"
PAR = json.load(open(seal.ROOT / "reports_cef/onsager_params.json"))["M"]
G = {}


def bt(S, m="FULL", a=A, b=B, mult=1.0, borrow=0.03):
    return on.backtest(S, PAR[m]["coef"], PAR[m]["H"], a, b, 12, mult, borrow, scale=PAR[m]["scale"])


def init(path):
    G["S"] = pickle.load(open(path, "rb"))


def shuffled(seed):
    """Peer labels permuted each month, coefficients and H refitted on 1999-2012, then the same test."""
    rng, Z = np.random.default_rng(seed), []
    for s in G["S"]:
        q = rng.permutation(len(s["x"])); x = s["x"].to_numpy()
        Pq = s["P"][np.ix_(q, q)]; F = s["F"].copy(); F["peer"] = -(x - Pq @ x)
        Z.append({**s, "F": F, "P": Pq})
    c, _ = on.fit(Z, "1999-01-01", D)
    return on.stats(on.backtest(Z, c, on.horizon(Z, c, D), A, B, 12), 12)["sr_net"]



if __name__ == "__main__":
    S = on.states(B, "M")
    f, o = bt(S), bt(S, "OWN")
    rows = {"OWN": on.stats(o, 12), "FULL": on.stats(f, 12), "FULL 2013-2018": on.stats(f[f.index <= M1], 12), "FULL 2019-2024": on.stats(f[f.index > M1], 12),
            "FULL stress": on.stats(bt(S, mult=1.5, borrow=.06), 12), "OWN stress": on.stats(bt(S, "OWN", mult=1.5, borrow=.06), 12),
            "FULL design": on.stats(bt(S, a="2002-01-01", b=D), 12), "FULL design stress": on.stats(bt(S, a="2002-01-01", b=D, mult=1.5, borrow=.06), 12)}
    rows["FULL"]["t_over_OWN"] = on.stats(f, 12, o["net"])["t"]
    rows["OWN"]["t_over_FULL"] = on.stats(o, 12, f["net"])["t"]
    print(pd.DataFrame(rows).T.round(3).to_string())
    for n, k in (("FULL", f), ("OWN", o)):
        print(n, "net %/yr", (k.net.groupby(k.index.year).sum() * 100).round(1).to_dict(), "positive months %.2f" % (k.net > 0).mean())
    r = rows["FULL"]
    bar = {"1 net Sharpe >= 1": r["sr_net"] >= 1, "2 alpha t >= 2.5": r["t"] >= 2.5, "3 halves > 0": min(rows["FULL 2013-2018"]["ann_net"], rows["FULL 2019-2024"]["ann_net"]) > 0,
           "4 stress > 0": rows["FULL stress"]["ann_net"] > 0, "5 physics t >= 2": r["t_over_OWN"] >= 2}
    bar = {k: bool(v) for k, v in bar.items()}
    print(bar, "PASS" if all(bar.values()) else "FAIL", flush=True)
    keep = ("F", "P", "x", "y", "signal", "entry", "exit", "hs", "sd", "corr", "dv")
    slim = [{k: (v.astype("float32") if k == "corr" else v) for k, v in s.items() if k in keep and not (k == "corr" and s["exit"] < pd.Timestamp("2012-05-01"))} for s in S]
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as fh:
        pickle.dump(slim, fh)
    with ProcessPoolExecutor(6, initializer=init, initargs=(fh.name,)) as ex:
        z = pd.Series(list(ex.map(shuffled, range(36))))
    os.unlink(fh.name)
    null = dict(mean=z.mean(), p95=z.quantile(.95), max=z.max(), p=(1 + (z >= r["sr_net"]).sum()) / (len(z) + 1))
    print("shuffled networks, net Sharpe:", {k: round(float(v), 3) for k, v in null.items()})
    f.to_csv(run.OUT / "onsager_test_monthly.csv")
    run.log({"mode": "onsager_test", "results": rows, "null": null, "bar": bar})
