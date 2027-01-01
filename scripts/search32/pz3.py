"""Bond rolls once more: one event per quarter (mean of the three contracts), calendar spread included, and pressure on price by days around the roll."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import d
ev, path = [], []
for i, nm in {762474: "BUND", 762475: "BOBL", 762476: "SCHATZ"}.items():
    x = d[d.id == i]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]).copy(); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))); E = np.sort(x.expiration.unique()); P = x.pivot_table(index="date", columns="expiration", values="r"); V = x.pivot_table(index="date", columns="expiration", values="vol").fillna(0)
    for a, b in zip(E[:-1], E[1:]):
        t = V.index[V.index <= a]
        if len(t) < 40 or b not in P: continue
        sh = (V[b] / (V[a] + V[b])).reindex(t[-15:]); sd = P[b].reindex(t[-80:-15]).std(); sd = P[a].reindex(t[-80:-15]).std() if not sd > 0 else sd; r = P[b] / sd; c = (P[a] - P[b]) / (P[a] - P[b]).reindex(t[-60:]).std(); n = V.index.get_loc(t[-1]); ev.append({"c": nm, "q": pd.Timestamp(a), "share": sh.iloc[-7:-3].mean(), "after": r.iloc[n - 1:n + 5].sum(), "after10": r.iloc[n - 1:n + 10].sum(), "spread to end": c.iloc[n - 2:n + 1].sum()}); path += [{"k": k, "r": r.iloc[n + k], "c": c.iloc[n + k] if k <= 0 else np.nan} for k in range(-14, 11) if n + k < len(r)]
e = pd.DataFrame(ev); e["early"] = e.share - e.groupby("c").share.transform(lambda a: a.expanding().mean().shift(1)); q = e.groupby("q")[["early", "after", "after10", "spread to end"]].mean().dropna(); print("quarters", len(q)); [print(f"  early roll against {k}: corr {q.early.corr(q[k]):+.2f} t {q.early.corr(q[k]) * (len(q) - 2) ** .5 / (1 - q.early.corr(q[k]) ** 2) ** .5:+.1f}") for k in ("after", "after10", "spread to end")]
p = pd.DataFrame(path).groupby("k"); print("mean move in sd by day from last trading day"); print(pd.DataFrame({"price": p.r.mean(), "spread": p.c.mean(), "n": p.size()}).round(2).T.to_string())
