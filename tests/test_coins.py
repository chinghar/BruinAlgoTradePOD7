import numpy as np
import pandas as pd

from netspec.edge import coins as c


def _market(T=900, n=24, k=0.0, seed=0):
    """8-hour prices; with k > 0 the coin's last-day move partly comes back over the next day."""
    rng = np.random.default_rng(seed); ix = pd.date_range("2020-01-01 08:00", periods=T, freq="8h")
    r = np.zeros((T, n)); e = rng.normal(0, .015, (T, n)) + rng.normal(0, .02, (T, 1))
    for t in range(T): r[t] = e[t] - (k * (r[t - 6:t].sum(0) - r[t - 6:t].sum(0).mean()) if t >= 6 else 0)
    F = pd.DataFrame(100 * np.exp(r.cumsum(0)), ix, ["BTCUSDT"] + [f"C{i}USDT" for i in range(n - 1)])
    return dict(F=F, S=F, pay=F * 0 + rng.normal(1e-4, 5e-5, (T, n)), QF=F * 0 + rng.uniform(1e8, 3e8, (T, n)), QS=F * 0 + 2e8)


def test_states_use_no_later_bar_and_outcome_starts_one_bar_later():
    M = _market(); P, K = c.panel(M); t = P.t.unique()[30]
    Q, _ = c.panel({k: v[v.index <= t] for k, v in M.items()})
    cols = c.FULL + c.PRESSURE + c.PLAIN[1:] + c.RAWS[:5] + ["s", "dv"]
    assert np.allclose(P[P.t == t][cols], Q[Q.t == t][cols])
    i = M["F"].index.get_loc(t); r = P[(P.t == t) & (P.coin == "C2USDT")].iloc[0]; f = M["F"]["C2USDT"]
    assert np.isclose(r.ret, f.iloc[i + 4] / f.iloc[i + 1] - 1) and np.isclose(r.paid, M["pay"]["C2USDT"].iloc[i + 2:i + 5].sum())


def test_forecasts_do_not_change_when_the_future_does():
    M = _market(); P, _ = c.panel(M); f, _, _ = c.forecasts(P, c.FULL, "2020-06-01")
    cut = pd.Timestamp("2020-08-15"); Q = P.copy(); Q.loc[Q.t >= cut, "y"] = 9.0
    g, _, _ = c.forecasts(Q, c.FULL, "2020-06-01"); m = ((P.t < "2020-09-01") & (P.t >= "2020-06-01")).to_numpy()
    assert np.allclose(f[m], g[m])


def test_planted_fading_is_traded_at_a_profit_and_noise_is_not():
    out = []
    for k in (0.06, 0.0):
        P, K = c.panel(_market(1500, 24, k)); f, T, B = c.forecasts(P, c.FULL, "2020-06-01")
        o = c.backtest(P, K, f, T, "2020-06-01", "2021-05-01"); z = c.backtest(P, K, f, T, "2020-06-01", "2021-05-01", 2.0, o.attrs["scale"])
        assert np.allclose(o.net, o.price + o.fund - o.cost) and z.to.mean() < o.to.mean()
        out.append(o.net.mean() / o.net.std() * 365 ** .5)
    assert out[0] > 3 > 1.5 > out[1]


def test_suspended_coin_is_left_out():
    M = _market(400); M["QF"].iloc[300:330, 5] = 0.0
    P, _ = c.panel(M); t = M["F"].index[326]; t = P.t[P.t <= t].max()
    assert "C4USDT" not in set(P.coin[P.t == t]) and "C4USDT" in set(P.coin[P.t == P.t.min()]) and np.isfinite(P[c.PRESSURE + c.PLAIN]).all().all()
