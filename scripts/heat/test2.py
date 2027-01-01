"""One run of the frozen GAP candidate on 2013-2024 (PREREG.md)."""
import hashlib, json
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import cal2 as C
from netspec.edge import bt, heat, stocks
from podseven.data import ff12

A, B, N = pd.Timestamp("2013-01-01"), pd.Timestamp("2024-12-31"), 200
start = pd.Timestamp("2012-11-30")
F = stocks.factors_monthly()
X = C.prepare(B)
X = {k: v[v.index >= start] for k, v in X.items()}
X = {k: v.loc[:, X["elig"].any()] for k, v in X.items()}
s = C.sources(X)["sue"]
S = {"BASE": s, "FF12": None, "SIC2": None}
net, idx = heat.load_network(), X["ret"].index
sig, nul, diag = {}, {}, []
rng = np.random.default_rng(20261231)
sec12 = pd.DataFrame(np.array(ff12(X["sic"].fillna(0).astype(int).stack())).reshape(X["sic"].shape), idx, s.columns)
for k, g in (("FF12", sec12), ("SIC2", X["sic"] // 100)):
    S[k] = pd.DataFrame({t: s.loc[t] - s.loc[t].groupby(g.loc[t]).transform("mean") for t in idx}).T
for t in idx:
    nodes = s.columns[X["elig"].loc[t]].to_numpy()
    W = heat.weights(nodes, t, *net)
    lam, V = heat.eig(W)
    K = (V * (1 - np.exp(-3 * lam))) @ V.T
    x = s.loc[t, nodes].to_numpy()
    x0, ok, g = np.nan_to_num(x), np.isfinite(x), sec12.loc[t, nodes].to_numpy()
    sig[t] = pd.Series(np.where(ok, K @ x0, np.nan), nodes)
    diag.append((len(nodes), ok.sum(), (W.sum(1) > 0).mean()))
    Q = np.tile(np.arange(len(nodes)), (N, 1))
    for u in pd.unique(g):
        i = np.flatnonzero(g == u)
        Q[:, i] = rng.permuted(np.tile(i, (N, 1)), axis=1)
    Z = np.zeros((len(nodes), N))
    np.put_along_axis(Z, Q.T, np.tile(x0[:, None], (1, N)), axis=0)
    KZ = K @ Z
    nul[t] = np.where(ok[:, None], np.take_along_axis(KZ, Q.T, axis=0), np.nan), nodes
frame = lambda d: pd.DataFrame(d).T.reindex(index=idx, columns=s.columns)
S["GAP"] = frame(sig)
P = lambda sg, a=A, b=B, **k: C.perf(sg, X, "sqrtme", a, b, F, **k)
rows, nets = {}, {}
for k in ("BASE", "FF12", "SIC2", "GAP"):
    rows[k], nets[k] = P(S[k])
for k in ("BASE", "FF12", "SIC2"):
    q = P(S["GAP"], base=nets[k])[0]
    rows["GAP"][f"t_over_{k}"] = q["t"]
for bps in (0, 20, 30):
    rows[f"GAP_{bps}bps"] = P(S["GAP"], bps=bps)[0]
rows["GAP_delay1m"] = P(S["GAP"].shift(1))[0]
for a, b in ((2013, 2016), (2017, 2020), (2021, 2024)):
    for k in ("BASE", "GAP"):
        rows[f"{k}_{a}-{b}"] = P(S[k], pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{b}-12-31"))[0]
with ThreadPoolExecutor(4) as ex:
    n = pd.DataFrame(list(ex.map(lambda d: P(frame({t: pd.Series(m[:, d], nd) for t, (m, nd) in nul.items()}))[0], range(N))))
null = {m: dict(mean=n[m].mean(), p95=n[m].quantile(.95), p=(1 + (n[m] >= rows["GAP"][m]).sum()) / (N + 1)) for m in ("sr_net", "t")}
print("nodes, with news, share with peers:", np.mean(diag, axis=0).round(2))
print(pd.DataFrame(rows).T.round(3).to_string())
print("null", json.dumps(null))
o = pd.DataFrame(nets)
print((o.groupby(o.index.year).sum() * 100).round(1).T.to_string()); print(o.corr().round(2).to_string())
o.to_csv(heat.seal.ROOT / "reports_heat/test_monthly_net_returns.csv")
h = {f: hashlib.sha256((heat.seal.ROOT / f).read_bytes()).hexdigest() for f in ("reports_heat/PREREG.md", "src/netspec/edge/heat.py", "scripts/heat/cal2.py", "scripts/heat/test2.py")}
with open(heat.seal.ROOT / "reports_heat/trials.jsonl", "a") as fh:
    fh.write(json.dumps({"commit": bt.commit(), "mode": "test2", "sha256": h, "results": rows, "null": null}, default=float) + "\n")
