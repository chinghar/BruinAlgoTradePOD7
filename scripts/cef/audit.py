"""Try to break the frozen pick on the design years (no data after 2012 is loaded)."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import cef, seal

C = json.load(open(seal.ROOT / "reports_cef/coefs.json"))["FULL"]
A, B, BK = "2002-01-01", "2012-12-31", "Q0.5"
show = lambda n, o: print(f"{n:34s}", {k: round(v, 3) for k, v in cef.stats(o).items() if k in ("sr_gross", "sr_net", "alpha", "t", "to", "funds")})
with ThreadPoolExecutor(3) as ex:
    P = dict(zip((3, 1, 10, 21), ex.map(lambda d: cef.panel(B, delay=d), (3, 1, 10, 21))))
S = P[3]
base = cef.backtest(S, C, BK, A, B); show("frozen pick", base)
for d in (1, 10, 21):
    show(f"trade {d} days after month-end", cef.backtest(P[d], C, BK, A, B))
show("stress: 1.5x cost, 6% borrow", cef.backtest(S, C, BK, A, B, 1.5, .06))
prev, con = None, {}
for t, s in S.items():
    if s["entry"] < pd.Timestamp(A): continue
    w = cef.weights(s, C, BK, prev); prev = w * (1 + s["y"])
    for k, v in (w * s["y"]).items(): con[k] = con.get(k, 0) + v
con = pd.Series(con).sort_values(ascending=False)
print("funds:", len(con), "share profitable: %.2f" % (con > 0).mean(), "top 10 share of gross: %.2f" % (con.iloc[:10].sum() / con.sum()))
drop = set(con.index[:20])


def sub(keep):
    out = {}
    for t, s in S.items():
        k = np.array([keep(s, n) for n in s["x"].index])
        if k.sum() < 40: continue
        out[t] = {**s, "F": s["F"][k], "P": s["P"][np.ix_(k, k)], "x": s["x"][k], "y": s["y"][k], "hs": s["hs"][k], "vol": s["vol"][k]}
    return out


show("minus 20 best funds (hindsight)", cef.backtest(sub(lambda s, n: n not in drop), C, BK, A, B))
show("only |discount| < 15%", cef.backtest(sub(lambda s, n: abs(s["x"][n]) < .15), C, BK, A, B))
show("half-spread < 15 bps", cef.backtest(sub(lambda s, n: s["hs"][n] < .0015), C, BK, A, B))
show("low-vol funds (<4%/month, bond-like)", cef.backtest(sub(lambda s, n: s["vol"][n] < .04), C, BK, A, B))
show("higher-vol funds (>=4%/month)", cef.backtest(sub(lambda s, n: s["vol"][n] >= .04), C, BK, A, B))
print("net by year %:", (base.net.groupby(base.index.year).sum() * 100).round(1).to_dict())
print("long minus universe, net of long costs: %.3f/yr" % ((base["long"] - base["univ"] - base["cost"] / 2).mean() * 12))
