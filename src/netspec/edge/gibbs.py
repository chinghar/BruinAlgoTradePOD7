"""Gibbs portfolio of coupled oscillators on the TNIC graph (reports_gibbs/PREREG.md)."""
import numpy as np

A_GRID = np.geomspace(0.002, 20, 20)  # m + g
SHARE = 1 - np.geomspace(1e-6, 1, 40)  # g / (m + g)


def laplacian(W):
    """Spring network: (D - W) / mean degree. Uniform motion costs nothing, so the market mode is set by m alone."""
    d = W.sum(1)
    return (np.diag(d) - W) / d.mean()


def corr(L, a, share):
    """Correlation implied by K^-1, K = a I + L - (share a / n) 11', with a = m + g and share = g / a."""
    return _corr(np.linalg.inv(a * np.eye(len(L)) + L), a, share)


def _corr(Ai, a, share):
    b, k = Ai.sum(1), share * a / len(Ai)
    S = Ai + np.outer(b, b) * k / (1 - k * b.sum())  # Sherman-Morrison
    d = 1 / np.sqrt(np.diag(S))
    return S * d[:, None] * d[None, :]


def fit(L, linked, rho_all, rho_link):
    """(a, share) whose implied mean correlations over all pairs and linked pairs are closest to the observed two."""
    lam, V = np.linalg.eigh(L)
    n, best = len(L), (np.inf, None)
    nl, lk = max(linked.sum(), 1), linked.astype(float)
    for a in A_GRID:
        Ai = (V / (lam + a)) @ V.T
        AL, b, dA = Ai * lk, Ai.sum(1), np.diag(Ai)
        for sh in SHARE:
            k = sh * a / n
            c = k / (1 - k * b.sum())  # same as _corr, without building the matrix
            d = 1 / np.sqrt(dA + c * b ** 2)
            e = (d @ Ai @ d + c * (d @ b) ** 2 - n) / (n * (n - 1)) - rho_all, (d @ AL @ d + c * (d * b) @ lk @ (d * b)) / nl - rho_link
            e = e[0] ** 2 + e[1] ** 2
            if e < best[0]:
                best = (e, (a, sh))
    return best[1]


def solve(S, tau, tol=1e-6, iters=20000):
    """argmin over the simplex of w'Sw/2 - T H(w), T = tau * (1'S1 / n^2), by damped fixed-point steps in log w."""
    n = len(S)
    S = S / (S.sum() / n ** 2)  # units: equal-weight variance = 1, so T = tau
    w = np.full(n, 1 / n)
    F = lambda x: x @ S @ x / 2 + tau * (x * np.log(np.maximum(x, 1e-300))).sum()
    eta, f = 0.5, F(w)
    for _ in range(iters):
        target = -(S @ w) / tau
        target -= target.max()
        lw = (1 - eta) * np.log(np.maximum(w, 1e-300)) + eta * target
        x = np.exp(lw - lw.max())
        x /= x.sum()
        fx = F(x)
        if fx > f + 1e-14:
            eta /= 2
            if eta < 1e-7:
                break
            continue
        done = np.abs(x - w).sum() < tol * eta
        w, f, eta = x, fx, min(eta * 1.1, 0.9)
        if done:
            break
    return w
