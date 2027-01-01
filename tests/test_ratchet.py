import numpy as np
import pandas as pd

from netspec.edge import ratchet as rt


def _M(n=300):
    mid = np.full((n, 3), 10.0)
    mid[60:100, 0] = 9.7; mid[100:200, 0] = 9.9; mid[200:, 0] = 10.8   # below the wall, later escapes
    mid[:, 1] = 10.3                                                    # always above the wall
    mid[60:, 2] = 9.7                                                   # below the wall, merger closes at row 150
    r = np.vstack([np.zeros(3), mid[1:] / mid[:-1] - 1])
    return dict(mid=mid, r=r, hs=np.full((n, 3), .001), dv=np.full((n, 3), 1e6), wall=np.full((n, 3), 10.0), days=pd.bdate_range("2011-01-03", periods=n), rf=np.zeros(n),
                a=np.zeros(3, int), end=np.array([n, n, 150]), last=np.array([n, n, 140]))


def test_enters_below_the_wall_leaves_on_escape_and_before_the_merger():
    H = rt.holdings(_M())
    assert np.flatnonzero(H[:, 0])[[0, -1]].tolist() == [60, 199]
    assert not H[:, 1].any()
    assert np.flatnonzero(H[:, 2])[[0, -1]].tolist() == [60, 138]
    assert rt.holdings(_M(), ratchet=False)[:, 1].any()


def test_first_drop_is_not_earned_and_costs_are_charged():
    M = _M(); o = rt.backtest(M, rt.holdings(M), "2011-01-01", "2012-12-31")
    assert np.isclose(o.gross.sum(), .05 * (9.9 / 9.7 - 1) + .05 * (9.9 / 9.7) * (10.8 / 9.9 - 1), atol=1e-4)  # the fall at row 60 is missed, both rises are earned
    assert np.allclose(o.gross - o.net, o.cost) and o.cost.sum() > 0


def test_a_broken_wall_is_left_for_good():
    M = _M(); M["mid"][120:130, 0] = 8.0
    H = rt.holdings(M)
    assert H[119, 0] and not H[120:, 0].any()
