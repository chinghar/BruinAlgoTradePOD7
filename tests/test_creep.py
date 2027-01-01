import numpy as np, pandas as pd
from netspec.edge import creep


def market(kappa, n=1500, seed=0):
    r = np.random.default_rng(seed); i = pd.bdate_range("2008-01-01", periods=n); x = pd.Series(r.normal(0, .01, n), i); w = creep.push(x).shift(1).fillna(0)
    return pd.DataFrame({y: .6 * x + kappa * w + r.normal(0, .006, n) for y in creep.YEARS}, i), x


def test_finds_planted_creep_and_nothing_without_it():
    sharpe = lambda k: (lambda g: g.mean() / g.std() * 252 ** .5)(creep.book(*(m := market(k)), creep.push(m[1]))[0][300:])
    assert sharpe(.05) > 2 and abs(sharpe(0)) < 1.2


def test_position_uses_no_later_price():
    D, x = market(.05); g, t = creep.book(D, x, creep.push(x)); D2, x2 = D.copy(), x.copy(); D2.iloc[1000:] = .05; x2.iloc[1000:] = -.05; g2, t2 = creep.book(D2, x2, creep.push(x2))
    assert np.allclose(g[:1000], g2[:1000]) and np.allclose(t[:1000], t2[:1000])
