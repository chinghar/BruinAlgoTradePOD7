import numpy as np
import pandas as pd

from netspec.edge import driven as d


def _P(T=900, seed=0, poke=None):
    rng = np.random.default_rng(seed); D = pd.bdate_range("2003-01-01", periods=T); R = pd.DataFrame(rng.normal(0, [.01, .004, .008], (T, 3)), D, d.A3)
    if poke is not None:
        R.iloc[poke:] *= -5
    return dict(days=D, R=R, move=R * .9, hold=R.copy(), hs=pd.DataFrame(1e-5, D, d.A3))


def test_kernel_and_calendar_lean_with_the_sale_then_against_it():
    assert d.kernel(-.5) < 0 < d.kernel(.5) and abs(d.kernel(8.5)) < abs(d.kernel(.5))
    P = _P(); P["R"][:] = 0.0; P["R"]["SPY"] = .002; P["move"] = P["R"].copy(); c = d.calendar(P); e = np.flatnonzero(P["days"].to_period("M")[1:] != P["days"].to_period("M")[:-1])[3]
    assert c.iloc[e - 1] < 0 < c.iloc[e] and c.iloc[e] > c.iloc[e + 5] > 0


def test_stickslip_sells_winners_and_population_slips():
    P = _P(); P["R"][:] = 0.0; P["move"] = P["R"].copy(); P["R"].iloc[10, 0] = P["move"].iloc[10, 0] = .03; q = d.stickslip(P)
    assert q.iloc[10] < q.iloc[11] < 0 and q.iloc[9] == 0


def test_positions_ignore_the_future():
    A = [(x, 10) for x in pd.date_range("2003-02-10", "2006-06-10", freq="MS")]; a, b = (d.positions(_P(poke=k), A)["ALL"] for k in (None, 700))
    assert np.allclose(a.iloc[400:700], b.iloc[400:700]) and a.iloc[400:].notna().all().all()
    o = d.backtest(_P(), a, pd.Series(0.0, a.index), "2004-08-01", "2006-06-01"); assert .05 < o.gross.std() * 252 ** .5 < .2 and (o.cost > 0).all()
