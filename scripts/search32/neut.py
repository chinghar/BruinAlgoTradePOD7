"""Neutral returns: every day's return in daily sd, less industry, size, momentum, volatility and beta effects (regression across stocks, traits known the day before)."""
from wide import *
import pathlib
f_ = pathlib.Path(__file__).parent / "neut.npz"
mk = np.nanmean(np.where(ok, np.clip(R, -.25, .25), np.nan), 1); rc_ = np.clip(R, -.25, .25); mm = lambda x: pd.DataFrame(x).rolling(250, min_periods=60).mean().shift().to_numpy()
if f_.exists(): beta_ = np.load(f_)["beta"]; nr = np.load(f_)["nr"]
else:
    beta_ = ((mm(rc_ * mk[:, None]) - mm(rc_) * mm(mk[:, None])) / np.maximum(mm(mk[:, None] ** 2) - mm(mk[:, None]) ** 2, 1e-9)).clip(-1, 4); beta_ = np.nan_to_num(beta_, nan=1.).astype("float32")
def resid(Y, t):
    """Y: stocks' values on day t (nan = missing); regress on industry means, traits and beta, weights 1."""
    j = np.flatnonzero(ok[t] & np.isfinite(Y) & np.isfinite(sd[t])); o = np.full(N, np.nan, "float32")
    if len(j) < 200: return o
    F = np.column_stack([E_[t, j], beta_[t, j]]).astype(float); y = Y[j].astype(float); g_ = ind[j]; cnt = np.bincount(g_, minlength=ind.max() + 1); dm = lambda q: q - (np.stack([np.bincount(g_, weights=c, minlength=ind.max() + 1) for c in (q.T if q.ndim > 1 else [q])], -1) / np.maximum(cnt, 1)[:, None])[g_].reshape(q.shape); F = dm(F); y = dm(y); F = F[:, F.std(0) > 1e-9]; o[j] = y - F @ np.linalg.lstsq(F, y, rcond=None)[0]; return o
if not f_.exists():
    nr = np.stack([resid(np.where(np.isfinite(rel_[t]), np.clip(R[t] / sd[t], -8, 8), np.nan), t) for t in range(T)]); np.savez(f_, beta=beta_, nr=nr)
ncs = np.cumsum(np.nan_to_num(nr), 0)
if __name__ == "__main__": print(E_.shape, "daily std of neutral returns in sd", np.nanstd(nr[ok]).round(3), "beta mean", beta_[ok].mean().round(2))
