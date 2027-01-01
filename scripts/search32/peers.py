"""Gap to the 10 most correlated stocks, rebuilt each month from the past 250 days; saved once for all screens. 1998-2012."""
import numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).parent; L = lambda n: pd.read_parquet(O / f"{n}.parquet").astype("float32"); r, me, prc = L("r"), L("me"), L("prc"); D = r.index; X = r.values.clip(-.5, 1)
mk = np.nanmean(np.where(me.shift(1).rank(axis=1, ascending=False) <= 1500, X, np.nan), 1); G = np.full(X.shape, np.nan, "float32"); rk = me.shift(1).rank(axis=1, ascending=False).values; px = prc.shift(1).values
first = np.flatnonzero(pd.Series(D.to_period("M")).ne(pd.Series(D.to_period("M")).shift()).values)
for a, b in zip(first, np.r_[first[1:], len(D)]):
    if a < 252: continue
    u = np.flatnonzero((rk[a] <= 1500) & (px[a] >= 5) & (np.isfinite(X[a - 250:a]).mean(0) > .9)); W = np.nan_to_num(X[a - 250:a, u] - mk[a - 250:a, None]); W = W - W.mean(0); W /= np.sqrt((W ** 2).sum(0)) + 1e-9; C = W.T @ W; np.fill_diagonal(C, -9)
    N = np.argpartition(-C, 10, axis=1)[:, :10]; x = X[a:b][:, u]; G[a:b][:, u] = x - np.nanmean(x[:, N], axis=2)
pd.DataFrame(G, D, r.columns).to_parquet(O / "gap.parquet"); print(np.isfinite(G).sum(1)[300::500])
