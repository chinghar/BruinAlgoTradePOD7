"""E7 density matrix of a network's Pearson correlation matrix: rho = C/n.

A description of correlation structure only; no quantum claim is made.
"""
import numpy as np

TOL = 1e-10


def corr(E):
    """Pearson correlation of the columns of E (rows = days)."""
    Z = E - E.mean(0)
    s = np.sqrt((Z * Z).sum(0))
    Z = Z / s
    return np.clip(Z.T @ Z, -1.0, 1.0)


def rho(C):
    C = np.asarray(C, float)
    n = len(C)
    r = C / n
    assert np.allclose(r, r.T, atol=1e-12), "density matrix not symmetric"
    lam = np.linalg.eigvalsh(r)
    assert lam.min() >= -TOL, f"density matrix not PSD (min eigenvalue {lam.min():.3e})"
    assert abs(np.trace(r) - 1.0) < 1e-9, f"density matrix trace {np.trace(r)} != 1"
    return r


def spectrum(r):
    return np.clip(np.linalg.eigvalsh(r), 0.0, None)


def entropy(r):
    lam = spectrum(r)
    lam = lam[lam > 0]
    return float(-(lam * np.log(lam)).sum())


def purity(r):
    return float((spectrum(r) ** 2).sum())


def top_share(r):
    return float(spectrum(r).max())


def describe(C):
    r = rho(C)
    return {"n": len(C), "entropy": entropy(r), "purity": purity(r), "top_share": top_share(r),
            "avg_corr": float(C[np.triu_indices(len(C), 1)].mean())}


def coherence(C, kind):
    """c in [0, 1] (avgcorr may be negative): 0 for uncorrelated stocks, 1 for identical stocks."""
    n = len(C)
    if kind == "none":
        return 1.0
    if kind == "avgcorr":
        return float(np.asarray(C)[np.triu_indices(n, 1)].mean())
    r = rho(C)
    if kind == "entropy":
        return 1.0 - entropy(r) / np.log(n)
    if kind == "purity":
        return (n * purity(r) - 1) / (n - 1)
    if kind == "top_share":
        return (n * top_share(r) - 1) / (n - 1)
    raise ValueError(kind)
