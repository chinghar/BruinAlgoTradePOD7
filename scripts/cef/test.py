"""The single 2013-2024 run of the frozen pick (reports_cef/PREREG.md)."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from netspec.edge import cef, seal
import run

C = json.load(open(seal.ROOT / "reports_cef/coefs.json"))
A, M1, M2, B, BK = "2013-01-01", "2018-12-31", "2019-01-01", "2024-12-31", "Q0.5"


def shuffled(args):
    """Peer labels permuted each month; coefficients refitted on 1999-2012, then the same test."""
    seed, S = args
    rng, Z = np.random.default_rng(seed), {}
    for t, s in S.items():
        q = rng.permutation(len(s["x"]))
        P = s["P"][np.ix_(q, q)]
        F = s["F"].copy()
        F["peer"] = -(s["x"] - P @ s["x"].to_numpy())
        Z[t] = {**s, "F": F, "P": P}
    c, tt = cef.fit(Z, "1999-01-01", "2012-12-31")
    r = cef.stats(cef.backtest(Z, c, BK, A, B))
    return r["sr_net"], r["sr_gross"], r["t"], tt["peer"]


def bands(S, a, b, k=5):
    """Reversion speed per eigenvalue band of the symmetric normalized Laplacian of the peer network."""
    X, Y, G, Lm = [[] for _ in range(k)], [[] for _ in range(k)], [[] for _ in range(k)], []
    for n, (t, s) in enumerate(S.items()):
        if not (pd.Timestamp(a) <= t and s["exit"] <= pd.Timestamp(b)): continue
        W = (s["P"] + s["P"].T) / 2; d = 1 / np.sqrt(W.sum(1))
        lam, V = np.linalg.eigh(np.eye(len(W)) - d[:, None] * W * d[None, :])
        cx, cy = V.T @ (s["x"] - s["x"].mean()).to_numpy(), V.T @ (s["y"] - s["y"].mean()).to_numpy()
        g = np.arange(len(lam)) * k // len(lam); Lm.append([lam[g == j].mean() for j in range(k)])
        for j in range(k): X[j].append(-cx[g == j]); Y[j].append(cy[g == j]); G[j].append(np.full((g == j).sum(), n))
    out = []
    for j in range(k):
        x, y, g = map(np.concatenate, (X[j], Y[j], G[j])); be = x @ y / (x @ x)
        se = np.sqrt((pd.Series(x * (y - be * x)).groupby(g).sum() ** 2).sum()) / (x @ x)
        out.append((np.mean(Lm, axis=0)[j], be, be / se))
    return pd.DataFrame(out, columns=["eigenvalue", "monthly reversion", "t"]).round(4)


if __name__ == "__main__":
    S = cef.panel(B)
    rows, nets = run.table(S, C, [BK], A, B)
    o, f = nets[f"FULL_{BK}"], rows[f"FULL_{BK}"]
    for n, a, b in (("2013-2018", A, M1), ("2019-2024", M2, B)):
        rows[f"FULL {n}"] = cef.stats(cef.backtest(S, C["FULL"], BK, a, b))
    rows["FULL stress"] = cef.stats(cef.backtest(S, C["FULL"], BK, A, B, 1.5, .06))
    for d in (1, 10):
        rows[f"FULL trade day {d}"] = cef.stats(cef.backtest(cef.panel(B, "2012-10-31", d), C["FULL"], BK, A, B))
    lo = o.assign(net=o["long"] - o["univ"] - o["cost"] / 2, gross=o["long"] - o["univ"])
    rows["long leg minus universe"] = cef.stats(lo)
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("net by year %:", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict(), "| positive months %.2f" % (o.net > 0).mean())
    print("refit 2013-2024 (diagnostic):", {k: (round(v, 4), round(t, 1)) for (k, v), t in zip(*[cef.fit(S, A, B)[0].items(), cef.fit(S, A, B)[1].values()])})
    print("reversion by band 1999-2012\n", bands(S, "1999-01-01", "2012-12-31").to_string(), "\n2013-2024\n", bands(S, A, B).to_string())
    with ProcessPoolExecutor(5) as ex:
        z = pd.DataFrame(list(ex.map(shuffled, [(i, S) for i in range(100)])), columns=["sr_net", "sr_gross", "t", "peer_t_design"])
    null = dict(mean=z.sr_net.mean(), p95=z.sr_net.quantile(.95), max=z.sr_net.max(), p=(1 + (z.sr_net >= f["sr_net"]).sum()) / 101)
    print("shuffled networks, net Sharpe:", {k: round(v, 3) for k, v in null.items()})
    bar = {"1 net Sharpe >= 1": f["sr_net"] >= 1, "2 alpha t >= 2": f["t"] >= 2 and f["alpha"] > 0,
           "3 halves and stress > 0": min(rows[k]["ann_net"] for k in ("FULL 2013-2018", "FULL 2019-2024", "FULL stress")) > 0, "4 physics t >= 2": f["t_over_OWN"] >= 2}
    bar = {k: bool(v) for k, v in bar.items()}; print(bar, "PASS" if all(bar.values()) else "FAIL")
    o.to_csv(run.OUT / "test_monthly.csv")
    run.log({"mode": "test", "pick": BK, "results": rows, "null": null, "bar": bar})
