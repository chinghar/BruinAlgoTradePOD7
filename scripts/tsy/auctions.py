"""Candidate 10. `cal`: design screen 1998-2012. `test`: the frozen string once on 2013-2024."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from netspec.edge import bt, cef, string as st
import run


def evaluate(B, books, a, b, scales):
    nets, rows = {}, {}
    for m, V in books.items():
        o, _ = st.auction_book(B, V, a, b, scale=scales.get(m)); nets[m] = o
        z, _ = st.auction_book(B, V, a, b, 2.0, .0050, scale=o.attrs["scale"])
        rows[m] = {**cef.stats(o), "stress_sr": bt.sharpe(z["net"], 12), "stress_ann": z["net"].mean() * 12, "lev": o["lev"].mean(), "corr_bonds": o["net"].corr(o["univ"])}
    rows["FULL"]["t_over_WINDOW"] = cef.stats(nets["FULL"], nets["WINDOW"]["net"])["t"]
    return rows, nets


def placebo(B, tau, l, a, b, n=40):
    out = []
    for s in range(n):
        A = B["A"].copy(); A[:, 1] = np.random.default_rng(s).permutation(A[:, 1])
        out.append(bt.sharpe(st.auction_book(B, st.velocity(len(B["days"]), A, tau, l), a, b, scale=1.0)[0]["net"], 12))
    return np.array(out)


def cal():
    a, b = "1998-01-01", "2012-12-31"
    B = st.benchmark(1997, 2012); n, A = len(B["days"]), B["A"]
    yr = pd.Series(B["days"][A[:, 0].astype(int)].year).value_counts().sort_index().to_dict(); print("auctions by year", yr)
    _, q = st.auction_book(B, st.window(n, A), a, b)
    grid = {(tau, l): st.amplitude(q, st.velocity(n, A, tau, l), B["days"], a, b) for tau in (3, 5, 8) for l in (.35, .7, 1.4)}
    print("amplitude bp/day (t):", {k: (round(v[0] * 1e4, 2), round(v[1], 2)) for k, v in grid.items()})
    tau, l = max(grid, key=lambda k: grid[k][1]); print("pick tau, l:", tau, l)
    e = {k: [q[int(i) + k, list(st.TERMS).index(t)] for i, t in A if 0 <= int(i) + k < n - 1] for k in range(-8, 9)}
    print("own-maturity yield change, bp, day after close A+k:", {k: round(-np.nanmean(v) * 1e4, 2) for k, v in e.items()})
    rows, nets = evaluate(B, {"WINDOW": st.window(n, A), "FULL": st.velocity(n, A, tau, l)}, a, b, {})
    print(pd.DataFrame(rows).T.round(3).to_string())
    r, o = rows["FULL"], nets["FULL"]
    print("FULL net by year %", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict())
    main = r["sr_net"] >= 1 and r["t"] >= 2 and r["stress_ann"] > 0
    z = placebo(B, tau, l, a, b) if main else np.array([np.nan])
    print("shuffled maturities: mean %.2f, p95 %.2f" % (z.mean(), np.quantile(z, .95)))
    go = bool(main and (r["t_over_WINDOW"] >= 2 or r["sr_net"] > np.quantile(z, .95)))
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump({"tau": tau, "l": l, "scale": {m: x.attrs["scale"] for m, x in nets.items()}}, open(run.OUT / "frozen_auctions.json", "w"))
    run.log({"mode": "auctions_cal", "pick": [tau, l], "grid": {str(k): v for k, v in grid.items()}, "results": rows, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
