import numpy as np
import pandas as pd

from netspec.edge import coins, modes


def _m(T=1400, n=20, rho=0.0, seed=0):
    rng = np.random.default_rng(seed); ix = pd.date_range("2020-01-01 08:00", periods=T, freq="8h"); m = np.zeros(T)
    for t in range(1, T): m[t] = rho * m[t - 1] + rng.normal(0, .003)
    r = m[:, None] + rng.normal(0, .012, (T, 1)) + rng.normal(0, .015, (T, n)); F = pd.DataFrame(100 * np.exp(r.cumsum(0)), ix, ["BTCUSDT"] + [f"C{i}USDT" for i in range(n - 1)])
    return dict(F=F, S=F, pay=F * 0 + rng.normal(1e-5, 5e-6, (T, n)), QF=F * 0 + 2e8, QS=F * 0 + 2e8)


def test_targets_use_no_later_bar_and_volatility_is_bounded():
    M = _m(); P, _ = coins.panel(M); w = modes.targets(M, P); t = list(w)[60]
    N = {k: v[v.index <= t] for k, v in M.items()}; Q, _ = coins.panel(N)
    assert np.allclose(w[t], modes.targets(N, Q)[t])
    o = modes.backtest(P, w, "2020-01-01", "2021-12-31"); assert 0.01 < o.net.std() * 365 ** .5 < 0.13 and np.allclose(o.net, o.price + o.fund - o.cost)


def test_persistent_mode_pays_more_than_a_random_one():
    s = []
    for rho in (.98, 0.0):
        x = []
        for seed in range(3):
            M = _m(rho=rho, seed=seed); P, _ = coins.panel(M); o = modes.backtest(P, modes.targets(M, P), "2020-01-01", "2021-12-31"); x.append(o.net.mean() / o.net.std() * 365 ** .5)
        s.append(np.mean(x))
    assert s[0] > 1.5 and s[0] > s[1] + 1
