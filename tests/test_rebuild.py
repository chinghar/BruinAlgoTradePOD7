import importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sp = importlib.util.spec_from_file_location("rebuild", Path(__file__).resolve().parents[1] / "scripts/engine2/rebuild.py"); rb = importlib.util.module_from_spec(sp); sp.loader.exec_module(rb)


def test_optimizer_matches_a_general_solver():
    r = np.random.default_rng(0)
    for _ in range(5):
        n = 6; g, A, p, c, h = r.normal(0, 1, n), r.normal(0, 1, (n, 2)), r.normal(0, .5, n), np.full(n, .2), np.full(n, .1); z = rb.admm(g, A, p, c, h, np.full(n, .8))
        # split into moves up and down and into long and short parts, which makes the problem smooth
        f = lambda v: (lambda x: .5 * x @ x + .5 * ((A.T @ x) ** 2).sum() - g @ x + c @ (v[:n] + v[n:2 * n]) + h @ v[2 * n:])(p + v[:n] - v[n:2 * n]); x = lambda v: p + v[:n] - v[n:2 * n]
        s = minimize(f, np.zeros(3 * n), method="SLSQP", bounds=[(0, None)] * 3 * n, constraints=[{"type": "ineq", "fun": lambda v: v[2 * n:] + x(v)}, {"type": "ineq", "fun": lambda v: .8 - np.abs(x(v))}], options={"maxiter": 500, "ftol": 1e-12}); assert np.allclose(z, x(s.x), atol=1e-3)


def test_forecast_cannot_see_later_prices():
    r = np.random.default_rng(1); T, n, cut = 330, 40, 300; X = r.normal(0, .01, (2, T, n)); Y = X.copy(); Y[:, cut + 1:] = r.normal(0, .03, Y[:, cut + 1:].shape); out = []
    for N, D in (X, Y):
        L = rb.Learner(T, n, 1.0); f = []
        for t in range(T):
            L.morning(t, t // 60); a, b = L.arrive(t, "N", N[t]), L.arrive(t, "Y", D[t]); L.learn("N", a); L.learn("Y", b); L.R[t], L.vol[t], L.fine[t] = N[t] + D[t], 2.0, True
            f.append(L.forecast("N", t, t, t - 1, L.size("N", t)) if L.ok[t].any() else np.full(n, np.nan))
        out.append(np.array(f))
    a, b = np.nan_to_num(out[0]), np.nan_to_num(out[1]); assert np.abs(a[cut]).max() > 0 and np.array_equal(a[:cut + 1], b[:cut + 1]) and not np.allclose(a[cut + 1:], b[cut + 1:])
