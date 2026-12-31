"""Second day-night engine: one-day states added, forecasts stored only for stocks in the universe (reports_engine2/PREREG.md)."""
import numpy as np
import pandas as pd

WIN = (1, 5, 21, 126, 252)


def rows(P, W, book):
    """States of every stock in the universe on day t, one row each, ordered by day. book 'night': nights up to t, days up to t-1. book 'day': nights and days up to t."""
    ok, X, keep = P["ok"], [], []; T, I = np.nonzero(ok.to_numpy())
    for k in ("night", "day"):
        lag = 1 if (book, k) == ("night", "day") else 0
        e = P[k].sub(P[k].where(ok).mean(axis=1), axis=0).clip(-.25, .25).shift(lag); sd = e.rolling(60, min_periods=40).std().clip(lower=.002)
        for w in WIN:
            x = ((e if w == 1 else e.rolling(w, min_periods=max(w * 4 // 5, 4)).mean() * w ** .5) / sd).clip(-4, 4).fillna(0.0).to_numpy("float32"); X.append(x[T, I])
            if W and w in (1, 21):
                keep.append(x)
    keys = sorted(W or {})
    for x in keep:
        z = np.zeros_like(x)
        for a, b in zip(keys, keys[1:] + [len(z)]):
            i, w = W[a]; z[a:b][:, i] = x[a:b][:, i] @ w.T.astype("float32")
        X.append(z[T, I])
    return np.stack(X, 1), T, I


def forecasts(P, S, W, first, last, halves=(1, 3, 10), lam=.01, prior=None, n0=1e5):
    """{H: {night, day}} forecasts in return units, refitted each quarter on outcomes known by then, and the sums behind them.
    prior: sums taught by another market, C[k, quarter] = (A, b, n) known when that quarter begins; they weigh n0 stock-days."""
    D = P["days"]; q = (D.year * 4 + D.quarter - 1).to_numpy(); F, B, C = {h: {} for h in halves}, {}, {}; ok = P["ok"]
    for k in ("night", "day"):
        X, T, I = rows(P, W, k); p = X.shape[1]; sd = S[k].to_numpy(); e = P[k].sub(P[k].where(ok).mean(axis=1), axis=0).shift(-1).to_numpy()[T, I]; s = sd[T, I]; y = np.clip(e / s, -5, 5); good = np.isfinite(y)
        G = {}
        for j in range(q[0], q[-1] + 1):  # days whose outcome is known when quarter j + 1 begins: all but its last day, plus the last day of the quarter before
            d = np.flatnonzero(q == j); a, b = d[0] - 1, d[-1]; m = (T >= a) & (T < b) & good; Z = X[m].astype(float); G[j] = Z.T @ Z, Z.T @ y[m], m.sum()
        for h in halves:
            f, A, b, n = np.full(ok.shape, np.nan, "float32"), np.zeros((p, p)), np.zeros(p), 0.0; r = .5 ** (1 / (4 * h))
            for j in range(q[0], q[-1] + 1):
                C[h, k, j] = A, b, n; M, v = A, b
                if prior:
                    a0, b0, m0 = prior[k, j]; M, v = A + a0 * n0 / m0, b + b0 * n0 / m0
                if first * 4 <= j <= last * 4 + 3 and np.trace(M) > 0:
                    B[h, k, j] = c = np.linalg.solve(M + lam * np.trace(M) / p * np.eye(p), v); d = np.flatnonzero(q == j); m = (T >= d[0]) & (T <= d[-1]) & np.isfinite(s); f[T[m], I[m]] = (X[m] @ c) * s[m]
                A, b, n = A * r + G[j][0], b * r + G[j][1], n * r + G[j][2]
            F[h][k] = f
    return F, B, C


def vols(P):
    """Volatility of each stock's night and day return against the universe, known before the close of day t (as in the first engine)."""
    return {k: P[k].sub(P[k].where(P["ok"]).mean(axis=1), axis=0).clip(-.25, .25).rolling(60, min_periods=40).std().shift(lag).clip(lower=.002) for k, lag in (("night", 0), ("day", 1))}
