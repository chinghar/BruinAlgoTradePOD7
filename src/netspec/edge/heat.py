"""Heat equation on the TNIC peer graph with earnings surprises as sources: u = exp(-tau L) s (reports_heat/PREREG.md)."""
import numpy as np
import pandas as pd
import yaml

from podseven.data import ff12, links_on
from podseven.graph import build_W, tnic_year_in_force

from . import pead, seal, stocks

RAW = seal.ROOT / "data" / "raw"


def load_network():
    t = pd.read_parquet(RAW / "tnic3_upto2023.parquet")
    c = pd.read_parquet(RAW / "ccm_lnkhist_to2024.parquet").dropna(subset=["permno"])
    c = c.assign(gvkey=c.gvkey.astype(int), permno=c.permno.astype(int))
    c.loc[c.linkenddt >= "2024-12-31", "linkenddt"] = pd.NaT  # file was cut here: link still open
    return {y: g for y, g in t.groupby("year")}, c, yaml.safe_load(open(seal.ROOT / "config" / "params.yaml"))


def weights(nodes, t, tnic, ccm, p):
    """Point-in-time symmetric TNIC score matrix on `nodes` (permnos) at month-end t."""
    g2p = links_on(ccm[ccm.permno.isin(nodes)], t, p)
    e = tnic[tnic_year_in_force(t)]
    e = e[e.gvkey1.isin(g2p.index) & e.gvkey2.isin(g2p.index)]
    return build_W(nodes, pd.DataFrame({"permno1": g2p[e.gvkey1].values, "permno2": g2p[e.gvkey2].values, "score": e.score.values}))


def eig(W):
    """Eigenpairs of L. A node without peers keeps its own heat (its row of L is 0)."""
    d = W.sum(1)
    s = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.0)
    return np.linalg.eigh(np.diag((d > 0).astype(float)) - s[:, None] * W * s[None, :])


def kernel(lam, V, tau):
    return (V * np.exp(-tau * lam)) @ V.T


def inputs(p, statsum, actu):
    p = p.copy()
    p["pct"] = stocks.nyse_pct(p)
    X = {c: stocks.wide(p, c) for c in ["ret", "prc", "pct", "me", "sic"]}
    m = pead.surprises(statsum, actu, pead.link())
    X["sue"] = pead.sue_wide(m, X["ret"].index, X["ret"].columns, X["prc"], lag=1, keep=3)
    X["elig"] = (X["prc"] >= 5) & (X["pct"] >= 0.5) & X["ret"].notna()
    return X


def fields(X, taus, start, n_null=0, seed=20261231, network=None):
    """dict name -> (month x permno) signal: ('heat'|'peer', tau) and, for a single tau, ('null_*', draw)."""
    tnic, ccm, prm = network or load_network()
    el, idx = X["elig"], X["ret"].index
    out, diag = {}, []
    rng = np.random.default_rng(seed)
    src = X["sue"].where(el)
    src = src.rank(axis=1, pct=True).sub(0.5)

    def put(k, t, nodes, u):
        out.setdefault(k, {})[t] = pd.Series(u, index=nodes)

    for t in idx[idx >= start]:
        nodes = el.columns[el.loc[t]].to_numpy()
        s = src.loc[t, nodes].fillna(0.0).to_numpy()
        W = weights(nodes, t, tnic, ccm, prm)
        lam, V = eig(W)
        has_peer = W.sum(1) > 0
        diag.append((t, len(nodes), has_peer.mean(), (W > 0).sum(1).mean()))
        sec = pd.Series(ff12(X["sic"].loc[t, nodes].fillna(0).astype(int))).to_numpy() if n_null else None
        for tau in taus:
            K = kernel(lam, V, tau)
            K0 = K - np.diag(np.diag(K))
            put(("heat", tau), t, nodes, K @ s)
            put(("peer", tau), t, nodes, np.where(has_peer, K0 @ s, np.nan))
            if n_null:  # shuffled labels: K[q][:, q] s = (K z)[q] with z[q] = s
                Q = np.tile(np.arange(len(nodes)), (n_null, 1))
                for g in pd.unique(sec):
                    i = np.flatnonzero(sec == g)
                    Q[:, i] = rng.permuted(np.tile(i, (n_null, 1)), axis=1)
                Z = np.zeros((len(nodes), n_null))
                np.put_along_axis(Z, Q.T, np.tile(s[:, None], (1, n_null)), axis=0)
                KZ, K0Z = K @ Z, K0 @ Z
                for d, q in enumerate(Q):
                    put(("null_heat", d), t, nodes, KZ[q, d])
                    put(("null_peer", d), t, nodes, np.where(has_peer[q], K0Z[q, d], np.nan))
    S = {k: pd.DataFrame(v).T.reindex(index=idx, columns=el.columns) for k, v in out.items()}
    return S, pd.DataFrame(diag, columns=["month", "n", "share_with_peers", "mean_degree"]).set_index("month")
