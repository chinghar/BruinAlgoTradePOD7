"""Planted networks are recovered; a planted signal is traded; a no-signal market gives no edge."""
import numpy as np
import pytest

from podseven.costs import net, sharpe

from netspec import load_params, strategy, synthetic as sy

P = load_params()


@pytest.fixture(scope="module")
def mk():
    out = {}
    for sig in (True, False):
        m = sy.make_market(seed=1, signal=sig)
        qs, _ = sy.quarters(m, P)
        out[sig] = (m, qs)
    return out


def test_planted_networks_recovered(mk):
    m, qs = mk[True]
    g = m["truth"]["group"]
    for q in qs:
        nets = strategy.real_networks(q, P["method"])
        groups = [set(g[q["permno"][n] - 10000]) for n in nets]
        assert all(len(s) == 1 and -1 not in s for s in groups), groups   # every network is one planted group
        assert len({s.pop() for s in groups}) == len(groups)
        assert len(nets) >= 5                                              # most of the 8 groups found
        for n in nets:
            assert 5 <= len(n) <= 8


def test_pool_one_share_class_per_permco(mk):
    m, qs = mk[True]
    n = m["daily"].permno.nunique()
    for q in qs:
        assert not ({10000 + n - 1, 10000 + n - 2} <= set(q["permno"].tolist()))


def test_signal_traded_and_no_signal_no_edge(mk):
    res = {}
    for sig in (True, False):
        m, qs = mk[sig]
        r = strategy.run(qs, sy.daily_ret(m), P, "2002-01-01", "2004-12-31")
        res[sig] = r["periods"]
    assert sharpe(res[True].gross, 52) > 2.0
    assert abs(sharpe(res[False].gross, 52)) < 1.0
    assert sharpe(net(res[False], 10), 52) < 0.5


def test_random_networks_match_size_and_sector(mk):
    m, qs = mk[True]
    q = qs[0]
    nets = strategy.real_networks(q, P["method"])
    rn, fb = strategy.random_networks(q, nets, np.random.default_rng(0))
    assert [len(a) for a in rn] == [len(a) for a in nets]
    assert fb == 0
    for a, b in zip(nets, rn):
        assert sorted(q["sector"][a]) == sorted(q["sector"][b])
    flat = np.concatenate(rn)
    assert len(flat) == len(set(flat.tolist()))
