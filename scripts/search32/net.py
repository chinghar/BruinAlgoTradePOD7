"""Peer network: for every month the ten stocks whose market-relative daily returns moved most alike over the past 250 days. nb[m] = index array (N x 10), -1 where unknown; mo = month number of each day."""
from wide import *
import pathlib
f_ = pathlib.Path(__file__).parent / "net.npz"; mo = pd.factorize(D.to_period("M"))[0]
def build(k=10):
    e = np.clip(np.nan_to_num(np.where(np.isfinite(ret.to_numpy()), ret.to_numpy(), 0) - np.nanmean(np.where(ok, ret.to_numpy(), np.nan), 1)[:, None]), -.15, .15).astype("float32"); nb = np.full((mo.max() + 1, N, k), -1, "int16")
    for m in range(mo.max() + 1):
        a = np.flatnonzero(mo == m)[0]
        if a < 120: continue
        c = np.flatnonzero(ok[max(a - 21, 0):a + 21].any(0)); z = e[max(a - 250, 0):a][:, c]; z = (z - z.mean(0)) / np.maximum(z.std(0), 1e-9); K = z.T @ z; np.fill_diagonal(K, -np.inf); nb[m, c] = c[np.argpartition(-K, k, axis=1)[:, :k]]
    return nb
if f_.exists(): nb = np.load(f_)["nb"]
else: nb = build(); np.savez_compressed(f_, nb=nb)
def pmean(y, t, good):
    """Mean of y over each stock's peers on day t, peers with good data only."""
    q = nb[mo[t]]; k = (q >= 0) & good[np.maximum(q, 0)]; return np.where(k.sum(1) >= 3, np.where(k, y[np.maximum(q, 0)], 0).sum(1) / np.maximum(k.sum(1), 1), np.nan)
if __name__ == "__main__": print(nb.shape, (nb[:, :, 0] >= 0).sum(1)[[6, 12, 50, 100]]); g = pd.Series(ind); m = 60; c = np.flatnonzero(nb[m, :, 0] >= 0); print("share of peers in the same two-digit industry", (ind[nb[m, c]] == ind[c][:, None]).mean().round(2))
