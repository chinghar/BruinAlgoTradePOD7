"""VAR(1) objects of a small network on non-overlapping k-day residual sums (N2, N4, N5).

x: (T, n) standardised k-day sums. C1 = (1/T) sum x_{t+1} x_t'. Sigma = (1/T) sum x_t x_t'.
Q = (C1 - C1')/2 (irreversible / Lévy-area part). A = C1 Sigma^{-1}."""
import numpy as np


def fit(X):
    X = X - X.mean(0)
    T = len(X) - 1
    S = X[:-1].T @ X[:-1] / T
    C1 = X[1:].T @ X[:-1] / T
    Si = np.linalg.inv(S)
    ev, V = np.linalg.eigh(S)
    Sih = V @ np.diag(ev ** -0.5) @ V.T
    Q = (C1 - C1.T) / 2
    Qz = Sih @ Q @ Sih
    n = X.shape[1]
    iu = np.triu_indices(n, 1)
    EP = 2 * T * (Qz[iu] ** 2).sum()
    return dict(A=C1 @ Si, Q=Q, Si=Si, EP=EP, T=T)


def hodge(M):
    """Skew M on the complete graph: potential s_i = mean_j M_ij, gradient G_ij = s_i - s_j, curl share."""
    s = M.mean(1)
    G = s[:, None] - s[None, :]
    tot = (M ** 2).sum()
    return s, G, float(((M - G) ** 2).sum() / tot) if tot > 0 else np.nan


def nonnormal(A, H=4):
    """Spectral radius, reactivity (top eig of (A+A')/2), max_k ||A^k||_2 for k<=H, top right singular vector of A."""
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    react = float(np.linalg.eigvalsh((A + A.T) / 2)[-1])
    P, g = np.eye(len(A)), []
    for _ in range(H):
        P = A @ P
        g.append(np.linalg.norm(P, 2))
    U, s, Vt = np.linalg.svd(A)
    return dict(rho=rho, react=react, gmax=float(max(g)), v1=Vt[0], u1=U[:, 0], s1=float(s[0]))
