"""Phase model: chance that the report falls before expiry, from what is known at the signal close; then straddle returns by that chance against what the option prices. Walk-forward by year."""
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier as G
from sklearn.metrics import roc_auc_score
from netspec.edge import quake as q, heat
S = "scratch/"; W = pd.read_parquet(S + "ph1.parquet").reset_index(drop=True); P = pd.read_parquet(S + "slips.parquet").sort_values(["j", "day"])
D, names, M = q.moves(1997, 2012); day = D.to_numpy().astype("datetime64[D]").astype(int); T, N = len(D), len(names)
# own cycle
own = {j: (g.day.to_numpy(), g.slip.to_numpy()) for j, g in P.groupby("j")}; td = W.date.to_numpy().astype("datetime64[D]").astype(int); F = np.full((len(W), 7), np.nan)
for j, i in W.groupby("j").indices.items():
    if j not in own: continue
    a, s = own[j]; n = np.searchsorted(a, td[i], side="left")        # reports before the entry day
    for c, k in enumerate((1, 2, 3, 4)): ok = n >= k; F[i[ok], c] = s[n[ok] - k]
    F[i, 4] = td[i] - np.where(n > 0, a[np.maximum(n - 1, 0)], np.nan)
    cs, c2 = np.r_[0, np.cumsum(s)], np.r_[0, np.cumsum(s ** 2)]; m = np.maximum(n - 8, 0); k = np.maximum(n - m, 1); mu = (cs[n] - cs[m]) / k; F[i, 5] = np.where(n >= 3, mu, np.nan); F[i, 6] = np.where(n >= 3, np.sqrt(np.maximum((c2[n] - c2[m]) / k - mu ** 2, 0)), np.nan)
for c, k in enumerate(("s1", "s2", "s3", "s4", "since", "smean", "ssd")): W[k] = F[:, c]
# peers' slips seen in the last 40 trading days, the whole market's too
A, C = np.zeros((T, N)), np.zeros((T, N)); i = D.searchsorted(pd.to_datetime(P.day.to_numpy(), unit="D")); ok = i < T; np.add.at(A, (i[ok], P.j.to_numpy()[ok]), P.slip.clip(-15, 15).to_numpy()[ok]); np.add.at(C, (i[ok], P.j.to_numpy()[ok]), 1)
win = lambda X, n: (lambda c: c - np.vstack([np.zeros((n, N)), c[:-n]]))(np.cumsum(X, 0)); Aw, Cw = win(A, 40), win(C, 40); mk = Aw.sum(1) / np.maximum(Cw.sum(1), 1); ti = D.searchsorted(W.date) - 1; W["mkslip"] = mk[ti]; ps = np.full((T, N), np.nan, "float32"); net = heat.load_network()
for y in range(1998, 2013):
    t = np.flatnonzero(D.year == y); live = np.flatnonzero(Cw[t].any(0) | np.isfinite(M["r"][t]).any(0)); K = sp.csr_matrix(heat.weights(names[live], D[t[0]], *net)).astype(float); c = (K @ Cw[np.ix_(t, live)].T).T; x = (K @ (Aw[np.ix_(t, live)] - mk[t][:, None] * Cw[np.ix_(t, live)]).T).T; ps[np.ix_(t, live)] = x / (c + .15)
W["peerslip"] = ps[ti, W.j]; ex = td + W.next.to_numpy(); W["dow"] = (ex + 3) % 7; W["moy"] = pd.to_datetime(ex, unit="D").month; W["yr"] = W.date.dt.year; W["half"] = W.gap + 0.
base = ["gap", "dow", "moy", "next"]; cyc = base + ["s1", "s2", "s3", "s4", "since", "smean", "ssd"]; full = cyc + ["mkslip", "peerslip"]
for nm, X in (("base", base), ("cycle", cyc), ("peers", full)):
    W["p_" + nm] = np.nan
    for y in range(2001, 2013):
        tr, te = W.date < f"{y-1}-11-15", W.yr == y; W.loc[te, "p_" + nm] = G(max_iter=150, max_leaf_nodes=16, learning_rate=.06, min_samples_leaf=300, l2_regularization=5).fit(W.loc[tr, X], W.inside[tr]).predict_proba(W.loc[te, X])[:, 1]
V = W.dropna(subset=["p_peers"]).copy(); V.drop(columns=["moy"]).to_parquet(S + "ph2.parquet"); near = V.gap.abs() <= 10
for nm in ("base", "cycle", "peers"): print(nm, "AUC all %.3f near %.3f logloss %.4f" % (roc_auc_score(V.inside, V["p_" + nm]), roc_auc_score(V.inside[near], V["p_" + nm][near]), -np.mean(np.where(V.inside, np.log(V["p_" + nm].clip(1e-4)), np.log((1 - V["p_" + nm]).clip(1e-4))))))
V["pb"] = pd.cut(V.p_peers, [0, .03, .1, .3, .6, .8, .9, .97, 1], labels=False); print(V.groupby("pb").agg(n=("x", "size"), p=("p_peers", "mean"), act=("inside", "mean"), ret=("x", "mean"), iv=("ivx", "mean"), hs=("hs", "mean"), gap=("gap", "mean")).round(3).to_string())
def nw(x):
    return f"{x.mean()*100:+.2f}%({x.mean()/x.std()*len(x)**.5:+.1f})"
V["iq"] = V.groupby(["fri", "pb"]).ivx.rank(pct=True).mul(3).clip(0, 2.99).astype(int)
for a, c in (("2001", "2006"), ("2007", "2012")):
    U = V[(V.date >= a) & (V.date < str(int(c) + 1))]
    for b in range(8): print(a, b, " ".join(f"iv{k}: " + nw(U[(U.pb == b) & (U.iq == k)].groupby("fri").x.mean()) for k in range(3)))
