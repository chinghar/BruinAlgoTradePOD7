"""`cal` = 1998-2012 tau grid; `test TAU` = 2013-2024 once. See reports_gibbs/PREREG.md."""
import hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import bt, gibbs, heat, panel, seal, stocks
from podseven.data import ff12

OUT, E = seal.ROOT / "reports_gibbs", seal.ROOT / "data/v2/edge"
mode = sys.argv[1]
a, b = map(pd.Timestamp, ("1998-01-01", "2012-12-31") if mode == "cal" else ("2013-01-01", "2024-12-31"))
taus = [.1, .3, 1., 3.] if mode == "cal" else [float(sys.argv[2])]
X = {k: v[v.index <= b] for k, v in pd.read_pickle(E / "heat_inputs.pkl").items()}
D = pd.read_pickle(E / "osc_daily.pkl").loc[:b]
X["vol"] = stocks.wide(panel.load("late"), "vold").reindex_like(X["ret"]).rolling(12, min_periods=6).mean()
keep = X["elig"].any()
X = {k: v.loc[:, keep] for k, v in X.items()}
el = X["elig"] & X["vol"].gt(0)
idx = el.index[(el.index >= a - pd.offsets.MonthEnd(1)) & (el.index <= b)]
net = heat.load_network()


def graph(t):
    nodes = el.columns[el.loc[t]].to_numpy()
    W = heat.weights(nodes, t, *net)
    return nodes, W, gibbs.laplacian(W)


def params(t):
    nodes, W, L = graph(t)
    R = D.loc[:t].iloc[-252:].reindex(columns=nodes)
    ok = (R.notna().mean() >= .95).to_numpy()
    C = np.corrcoef(R.loc[:, ok].fillna(0).to_numpy().T)
    lk = (W > 0)[np.ix_(ok, ok)]
    n = len(C)
    ra, rl = (C.sum() - n) / (n * (n - 1)), C[lk].mean()
    f = gibbs.fit(L, W > 0, ra, rl); M = gibbs.corr(L, *f)
    return dict(model_all=(M.sum() - len(M)) / (len(M) * (len(M) - 1)), model_link=M[W > 0].mean(), rho_all=ra, rho_link=rl, net=f, nonet=ra)


fits = [t for i, t in enumerate(idx) if i == 0 or t.month == 6]


def month(t):
    nodes, W, L = graph(t)
    p = P[max(f for f in fits if f <= t)]
    s = X["vol"].loc[t, nodes].to_numpy()
    n, D2 = len(nodes), np.outer(s, s)
    C = gibbs.corr(L, *p["net"])
    N = np.full((n, n), p["nonet"]); np.fill_diagonal(N, 1.)
    me = X["me"].loc[t, nodes].to_numpy()
    out = {"VW": me / me.sum(), "EW": np.full(n, 1 / n), "INVVAR": s ** -2 / (s ** -2).sum()}
    for tau in taus:
        out[f"GIBBS_{tau}"], out[f"NONET_{tau}"] = gibbs.solve(C * D2, tau), gibbs.solve(N * D2, tau)
    if mode == "test":
        rng = np.random.default_rng([20261231, t.year, t.month])
        sec = np.asarray(ff12(X["sic"].loc[t, nodes].fillna(0).astype(int)))
        for d in range(20):
            q = np.arange(n)
            for g in pd.unique(sec):
                i = np.flatnonzero(sec == g); q[i] = rng.permutation(i)
            out[f"SHUF_{d}"] = gibbs.solve(C[np.ix_(q, q)] * D2, taus[0])
    return t, {k: pd.Series(v, nodes) for k, v in out.items()}


with ThreadPoolExecutor(min(6, (os.cpu_count() or 4) - 2)) as ex:
    P = dict(zip(fits, ex.map(params, fits)))
    res = dict(ex.map(month, idx))
F = stocks.factors_monthly()
R = X["ret"].loc[idx]


def stat(net_, to=0., gross=None):
    x = net_[(net_.index >= a) & (net_.index <= b)]
    f = F.reindex(x.index); e = x - f["RF"]; eq = (1 + x).cumprod()
    al, t, be = bt.alpha(e, f[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]], 6)
    dn = np.sqrt((e.clip(upper=0) ** 2).mean() * 12)
    return dict(n=len(x), sharpe=bt.sharpe(e, 12), sortino=e.mean() * 12 / dn, ret=x.mean() * 12, vol=x.std() * 12 ** .5,
                maxdd=(eq / eq.cummax().clip(lower=1) - 1).min(), to=to, beta=be["Mkt-RF"], alpha=al * 12, alpha_t=t)


rows, nets = {}, {}
mk = F["Mkt-RF"] + F["RF"]
rows["MARKET"], nets["MARKET"] = stat(mk), mk[(mk.index >= a) & (mk.index <= b)]
wts = {k: pd.DataFrame({t: r[k] for t, r in res.items()}).T.reindex(index=idx, columns=R.columns).fillna(0.) for k in res[idx[0]]}
for k, w in wts.items():
    o = bt.run(w, R, 10); rows[k], nets[k] = stat(o["net"], o["turnover"].iloc[1:].mean()), o["net"]
    if k.startswith("GIBBS"):
        rows[k + "_20bps"] = stat(bt.run(w, R, 20)["net"], o["turnover"].iloc[1:].mean())
        print(k, "median effective names", round((1 / (w ** 2).sum(axis=1)).median()), "median max weight", round(w.max(axis=1).median(), 4))
T = pd.DataFrame(rows).T
print(pd.DataFrame(P).T.iloc[::3].to_string()); print(T[~T.index.str.startswith("SHUF")].round(3).to_string())
extra = {}
if mode == "test":
    g, sh = rows[f"GIBBS_{taus[0]}"], T[T.index.str.startswith("SHUF")]["sharpe"].astype(float)
    m = rows["MARKET"]
    dif = nets[f"GIBBS_{taus[0]}"] - nets[f"NONET_{taus[0]}"]; dif = dif[dif.index >= a]
    extra = dict(shuf_mean=sh.mean(), shuf_p95=sh.quantile(.95), minus_nonet_sharpe=bt.sharpe(dif, 12),
                 rule1=bool(g["sharpe"] >= .5 and g["sharpe"] > m["sharpe"] and g["maxdd"] > m["maxdd"]),
                 rule2=bool(g["sharpe"] > rows[f"NONET_{taus[0]}"]["sharpe"] and g["sharpe"] > sh.quantile(.95)))
    print(extra)
    o = pd.DataFrame({k: v for k, v in nets.items() if not k.startswith("SHUF")}); o = o[(o.index >= a) & (o.index <= b)]
    o.to_csv(OUT / "test_monthly_returns.csv"); print((o.groupby(o.index.year).apply(lambda x: (1 + x).prod() - 1) * 100).round(1).T.to_string())
h = {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in ("reports_gibbs/PREREG.md", "src/netspec/edge/gibbs.py", "scripts/gibbs/run.py")}
with open(OUT / "trials.jsonl", "a") as fh:
    fh.write(json.dumps({"mode": mode, "taus": taus, "sha256": h, "results": rows, **extra}, default=float) + "\n")
