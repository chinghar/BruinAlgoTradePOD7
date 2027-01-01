import numpy as np
import pandas as pd

from netspec.edge import volosc as v


def test_hedged_straddle_is_fair_when_realized_equals_implied():
    rng, n, T = np.random.default_rng(0), 20000, np.arange(21, -1, -1) / 252
    for real, sign in ((.3, 0), (.4, 1), (.2, -1)):
        z = rng.normal(0, real * (1 / 252) ** .5, (22, n)) - real ** 2 / 504
        z[0] = 0
        S = 100 * np.exp(z.cumsum(0))
        s = .3 * T[0] ** .5
        price = 100 * 2 * (2 * v.norm.cdf(s / 2) - 1)
        pnl, traded = v.hedged(S, S * 0, np.full(n, 100.), np.full(n, .3), T)
        r = (pnl / price - 1).mean()
        assert abs(r) < .01 if sign == 0 else sign * r > .25
        assert traded.min() >= 0


def test_calendar_is_ordered_and_slip_book_is_balanced():
    c = v.calendar(pd.bdate_range("2001-01-01", "2002-12-31"))
    assert len(c) >= 22 and (c.signal < c.entry).all() and (c.entry < c["last"]).all() and (c.friday.dt.weekday == 4).all() and c.friday.dt.day.between(15, 21).all()
    rng = np.random.default_rng(1); F = pd.DataFrame({"nav": rng.normal(0, .3, 200)})
    s = dict(F=F, hs=pd.Series(.05, F.index), sc=pd.Series(.01, F.index))
    w = v.weights(s, {"nav": .5}, "SLIP")
    assert np.isclose(w.sum(), 0) and np.isclose(w.abs().sum(), 2) and w.abs().max() <= .051 and (w == 0).any()
