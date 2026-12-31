"""Multitaper cross-spectral density matrices, purity, phase lags, day-shuffle null (N1)."""
import numpy as np


def tapers(N, K):
    t = np.arange(1, N + 1)
    return np.array([np.sqrt(2 / (N + 1)) * np.sin(np.pi * k * t / (N + 1)) for k in range(1, K + 1)])


def spectra(X, K=7):
    """X: (N, n) demeaned. Returns freqs (rad/day) and S (F, n, n) Hermitian, rfft grid without 0 and pi."""
    N = X.shape[0]
    H = tapers(N, K)
    Y = np.fft.rfft(H[:, :, None] * X[None], axis=1)  # K, F, n
    S = np.einsum("kfi,kfj->fij", Y, Y.conj()) / K
    w = 2 * np.pi * np.fft.rfftfreq(N)
    keep = (w > 0) & (w < np.pi)
    return w[keep], S[keep]


def purity(S):
    tr = np.einsum("...ii->...", S).real
    return np.einsum("...ij,...ji->...", S, S).real / tr ** 2


def pick(w, S, pmin=5, pmax=40):
    """w*: within periods [pmin, pmax] days, the frequency of maximum purity."""
    band = (w >= 2 * np.pi / pmax) & (w <= 2 * np.pi / pmin)
    P = purity(S[band])
    j = int(np.argmax(P))
    return np.where(band)[0][j], float(P[j])


def lags(S_star, w_star):
    """Top eigenvector v of S(w*); d[i, j] = lag (days) of i behind j = (arg v_j - arg v_i)/w*, wrapped."""
    ev, V = np.linalg.eigh(S_star)
    v = V[:, -1]
    ph = np.angle(v)
    dphi = (ph[None, :] - ph[:, None] + np.pi) % (2 * np.pi) - np.pi
    return dphi / w_star, np.abs(v), ev[-1] / ev.sum()


def null_purity(X, K, n_shuf, rng, **kw):
    """Max-over-band purity under joint day permutations (keeps equal-time covariance, destroys timing)."""
    out = np.empty(n_shuf)
    for s in range(n_shuf):
        Xs = X[rng.permutation(len(X))]
        w, S = spectra(Xs, K)
        out[s] = pick(w, S, **kw)[1]
    return out
