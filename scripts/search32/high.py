"""Does a price react when an old high or low leaves the 52-week window? Placebo: windows nobody watches. 1997-2012."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.ndimage import maximum_filter1d
O = Path(__file__).parent; L = lambda n: pd.read_parquet(O / f"{n}.parquet").astype("float32")
r, lp, me, prc = (L(n) for n in ("r", "lp", "me", "prc")); ok = ((me.shift(1).rank(axis=1, ascending=False) <= 1500) & (prc >= 5) & r.notna()).values
p = lp.ffill(limit=5).values; R = np.nan_to_num(r.values); lr = np.log1p(np.clip(R, -.9, 3)); cum = np.cumsum(lr, 0); H = 5
sd = r.rolling(60, min_periods=40).std().values; T = len(p)
def rollmax(x, n): return pd.DataFrame(x).rolling(n, min_periods=n).max().values.astype("float32")
days = np.arange(620, T - H - 1, H); rows = []
def z(x, m): x = np.where(m, x, np.nan); x = x - np.nanmean(x); return np.nan_to_num(x / (np.nanstd(x) + 1e-12))
for N in (126, 180, 200, 225, 240, 246, 252, 258, 265, 280, 300, 350, 504):
    hi = rollmax(p, N); hs = rollmax(p, N - H); lo = -rollmax(-p, N); ls = -rollmax(-p, N - H)       # the window in H days' time holds today's last N-H days
    b = []
    for t in days:
        m = ok[t] & np.isfinite(hi[t]) & np.isfinite(sd[t]); fwd = np.clip((cum[t + H] - cum[t]) / (sd[t] * H ** .5), -4, 4)
        y = z(fwd, m); dh, dl = (hi[t] - hs[t]) / (sd[t] * H ** .5), (ls[t] - lo[t]) / (sd[t] * H ** .5)      # forced fall of the high, forced rise of the low, in own weekly sd
        X = np.c_[z(np.clip(dh, 0, 3), m), z(np.clip(dl, 0, 3), m), z(np.clip(p[t] - hi[t], -1, 0), m), z(np.clip(p[t] - lo[t], 0, 1.5), m), z(cum[t] - cum[t - 5], m), z(cum[t] - cum[t - 21], m), z(cum[t - 21] - cum[t - 252], m), z(sd[t], m)][m]
        b.append(np.r_[np.linalg.lstsq(X, y[m], rcond=None)[0][:4] * 1e4, (dh[m] > .5).mean(), (dl[m] > .5).mean()])
    b = np.array(b); rows.append([N, *b[:, :4].mean(0), *(b[:, :4].mean(0) / b[:, :4].std(0) * len(b) ** .5), *b[:, 4:].mean(0)])
print(pd.DataFrame(rows, columns=["window", "high leaves", "low leaves", "near high", "near low", "t high", "t low", "t near high", "t near low", "share high moves", "share low moves"]).round(2).to_string(index=False))
