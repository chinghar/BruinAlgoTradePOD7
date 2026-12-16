"""E8 Fourier peak test on daily increments, with AR(1) surrogates of the band maximum.

Never applied to prices, cumulative sums or overlapping sums: inputs are daily mode increments.
"""
from functools import lru_cache

import numpy as np


def band(W, pmin, pmax):
    """rfft bins whose period W/k lies in [pmin, pmax]."""
    return int(np.ceil(W / pmax)), int(np.floor(W / pmin))


def detrend(X):
    """Remove an OLS line from each row of X (..., W)."""
    W = X.shape[-1]
    t = np.arange(W) - (W - 1) / 2
    a = X.mean(-1, keepdims=True)
    b = (X * t).sum(-1, keepdims=True) / (t * t).sum()
    return X - a - b * t


def statistic(X, k_lo, k_hi):
    """max periodogram over bins k_lo..k_hi / mean periodogram over bins >= 1, and the argmax bin."""
    Xd = detrend(np.asarray(X, float)) * np.hanning(X.shape[-1])
    P = np.abs(np.fft.rfft(Xd, axis=-1)) ** 2
    seg = P[..., k_lo:k_hi + 1]
    return seg.max(-1) / P[..., 1:].mean(-1), k_lo + seg.argmax(-1)


def phi_hat(X):
    Xd = detrend(np.asarray(X, float))
    num = (Xd[..., 1:] * Xd[..., :-1]).sum(-1)
    return num / (Xd * Xd).sum(-1)


def ar1(phi, n, W, rng, burn=100):
    e = rng.standard_normal((n, W + burn))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    for t in range(1, W + burn):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x[:, burn:]


@lru_cache(maxsize=None)
def threshold(phi_r, W, k_lo, k_hi, n, pct, seed):
    """pct-th percentile of the band-max statistic over n AR(1) surrogates with phi = phi_r."""
    rng = np.random.default_rng([seed, int(round(phi_r * 1000)) + 10_000, W])
    s, _ = statistic(ar1(phi_r, n, W, rng), k_lo, k_hi)
    return float(np.percentile(s, pct))


def test(X, f, s):
    """X (m, W) daily increments. Returns (peak bool (m,), peak bin (m,)).
    f: method dict (fourier_*); s: surrogate dict."""
    X = np.atleast_2d(np.asarray(X, float))
    W = X.shape[-1]
    k_lo, k_hi = band(W, f["fourier_min_period"], f["fourier_max_period"])
    st, k = statistic(X, k_lo, k_hi)
    step = s["phi_step"]
    ph = np.clip(np.round(phi_hat(X) / step) * step, -0.95, 0.95)
    thr = np.array([threshold(round(float(v), 6), W, k_lo, k_hi, s["n"], s["pct"], s["seed"]) for v in ph])
    return st > thr, k


def sine_forecast(X, k, ahead):
    """OLS of X on [1, t, cos, sin] at bin k (t = 0..W-1); the sinusoid alone is extrapolated and summed
    over future offsets `ahead` (t = W-1+h). Trend and level are fitted jointly, not removed first."""
    X = np.atleast_2d(np.asarray(X, float))
    W = X.shape[-1]
    t = np.arange(W)
    out = np.empty(len(X))
    fut = W - 1 + np.asarray(ahead)
    for i, (x, kk) in enumerate(zip(X, np.atleast_1d(k))):
        w = 2 * np.pi * kk / W
        B = np.column_stack([np.ones(W), t, np.cos(w * t), np.sin(w * t)])
        c = np.linalg.lstsq(B, x, rcond=None)[0]
        out[i] = (np.column_stack([np.cos(w * fut), np.sin(w * fut)]) @ c[2:]).sum()
    return out
