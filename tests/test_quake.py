import numpy as np
import pandas as pd
from scipy.stats import norm

from netspec.edge import quake as q


def test_hedged_straddle_costs_its_black_scholes_price():
    rng = np.random.default_rng(0); n, days, iv = 20000, 15, .4; r = rng.normal(-iv ** 2 / 504, iv / 252 ** .5, (days, n)); S = np.vstack([np.full(n, 100.), 100 * np.exp(np.cumsum(r, 0))]); left = np.arange(days, -1, -1) * 365 / 252
    pay, traded = q.hedged(S, np.zeros(S.shape), np.full(n, 101.), np.full(n, iv), left, 0.); s = iv * (days / 252) ** .5; d = np.log(100 / 101) / s + s / 2; price = 100 * (2 * norm.cdf(d) - 1) - 101 * (2 * norm.cdf(d - s) - 1)
    assert abs(pay.mean() / price - 1) < .01 and pay.std() < np.abs(S[-1] - 101).std() / 2
    lazy, less = q.hedged(S, np.zeros(S.shape), np.full(n, 101.), np.full(n, iv), left, .2); assert less.mean() < traded.mean() and abs(lazy.mean() / price - 1) < .02


def _panel(seed=0, years=(1998, 2008), late=None):
    """Straddles that lose after shocks and gain when heat exceeds the priced volatility."""
    rng = np.random.default_rng(seed); rows = []
    for c, fri in enumerate(f for f in q.fridays(*years)):
        for d in range(2):
            n = 120; h = rng.normal(-1, .3, n); shock = rng.exponential(.3, n) * (rng.random(n) < .3); iv = h + rng.normal(0, .15, n) + .1 * shock; rv = h + rng.normal(0, .1, n); y = .8 * (rv - iv) - .1 * shock + rng.normal(0, .2, n)
            rows.append(pd.DataFrame(dict(t=c * 10 + d, fri=fri, date=fri - pd.Timedelta(days=20 - d), permno=np.arange(n), n=14 - d, h21=h, h63=h, h252=h, p_h21=h, p_h63=h, s252=h + rng.normal(0, .2, n), shock=shock, month=rng.normal(0, .1, n), year=rng.normal(0, .3, n), next=rng.integers(1, 90, n), due=rng.random(n) < .3, quake=3., iv=iv, rv=rv, y=y, hs=.02, traded=20., lev=12.)))
    Z = pd.concat(rows, ignore_index=True); Z["h63"] += rng.normal(0, .05, len(Z)); Z["h252"] += rng.normal(0, .05, len(Z)); Z["p_h21"] += rng.normal(0, .05, len(Z)); Z["p_h63"] += rng.normal(0, .05, len(Z))
    if late:
        k = Z.fri.dt.year >= late; Z.loc[k, "y"] = -3 * Z.y[k]; Z.loc[k, "rv"] += 1
    return Z


def test_law_is_learned_and_pays():
    Z = _panel(); f, W = q.walk(Z, [2007, 2008]); assert W[2008]["budget"] > .3 and W[2008]["shock memory"] < -.05
    k = Z.fri.dt.year >= 2007; tx = q.expected_trading(Z, [2007, 2008]); o = q.book(Z[k], f[k], tx[k]); assert o.net.mean() > 0 and np.allclose(o.net, o.gross - o.cost) and (o.gross.mean() > q.book(Z[k], -f[k], tx[k]).gross.mean())
    w = o.attrs["w"].w; a = w.groupby([Z.t[w.index], w > 0]).sum(); assert np.allclose(a.abs(), 1) and w.abs().max() <= .05 + 1e-3


def test_forecasts_ignore_later_years():
    A, B = _panel(), _panel(late=2008); k = A.fri.dt.year == 2007; fa, fb = (q.walk(Z, [2007])[0][k] for Z in (A, B)); assert fa.notna().all() and np.allclose(fa, fb)


def test_states_ignore_later_days(monkeypatch):
    rng = np.random.default_rng(1); D = pd.bdate_range("2004-01-01", periods=420); names = np.arange(5); r = rng.normal(0, .02, (420, 5)).astype("float32"); r[300, 2] = .3; monkeypatch.setattr(q, "reports", lambda D, n: pd.DataFrame({"i": [60, 125, 190, 255, 320, 385], "j": 2, "day": D[[60, 125, 190, 255, 320, 385]].to_numpy().astype("datetime64[D]").astype(int)}))
    M = lambda x: dict(r=x, rx=x, m=np.zeros(420, "float32"), px=None); late = r.copy(); late[351:] *= 4; a, b = q.states(D, names, M(r)), q.states(D, names, M(late))
    for c in a:
        assert np.allclose(a[c][:351], b[c][:351], equal_nan=True), c
    assert a["last"][300, 2] == 0 and a["shock"][301, 2] > a["shock"][320, 2] > 0 and np.isfinite(a["next"][330, 2])
