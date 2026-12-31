"""Monthly small networks: greedy groups of n stocks by Pearson correlation of market-residual returns.

At each month end m (formation window: the 252 trading days <= m), among stocks eligible in month m+1 with
>= 95% valid residuals in the window: repeatedly take the unassigned stock whose (n-1) most-correlated unassigned
peers have the highest mean correlation, form that group, remove it. Stop at `max_nets` groups or when the
group's mean pairwise correlation < `min_corr`. One share class per company is guaranteed by the universe."""
import pickle

import numpy as np
import pandas as pd

from . import dpanel

OUT = dpanel.OUT


def form(E, U, n=6, win=252, max_nets=60, min_corr=0.25):
    dates = E.index
    ends = dates.to_series().groupby(dates.to_period("M")).max().values
    out = {}
    for i, m in enumerate(ends[:-1]):
        pos = dates.get_loc(m)
        if pos + 1 < win:
            continue
        nxt = dates[pos + 1]
        elig = U.columns[U.loc[nxt].values]
        X = E.iloc[pos + 1 - win:pos + 1][elig]
        X = X.loc[:, X.notna().mean() >= 0.95]
        if X.shape[1] < 50:
            continue
        Z = (X - X.mean()) / X.std()
        Z = Z.fillna(0.0).values
        C = Z.T @ Z / (win - 1)
        np.fill_diagonal(C, -np.inf)
        cols = X.columns.values
        free = np.ones(len(cols), bool)
        nets = []
        while len(nets) < max_nets and free.sum() >= n:
            Cf = C[np.ix_(free, free)]
            idx = np.where(free)[0]
            top = -np.sort(-Cf, axis=1)[:, :n - 1]
            best = np.argmax(top.mean(1))
            peers = np.argsort(-Cf[best])[:n - 1]
            g = idx[np.r_[best, peers]]
            sub = C[np.ix_(g, g)]
            mc = sub[np.isfinite(sub)].mean()
            if mc < min_corr:
                break
            nets.append((tuple(cols[g]), float(mc)))
            free[g] = False
        out[pd.Timestamp(m)] = nets
    return out


def build(seg="late", **kw):
    from . import prep
    d = prep.load(seg)
    N = form(d["E"], d["U"], **kw)
    with open(OUT / f"nets_{seg}.pkl", "wb") as f:
        pickle.dump(N, f)
    return N


def load(seg="late"):
    with open(OUT / f"nets_{seg}.pkl", "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    N = build()
    k = sorted(N)
    print(len(k), k[0], k[-1], np.mean([len(v) for v in N.values()]), np.mean([c for v in N.values() for _, c in v]))
