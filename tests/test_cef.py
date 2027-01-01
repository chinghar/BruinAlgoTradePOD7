import numpy as np
import pandas as pd
import pytest

from netspec.edge import cef

COEF = {"inertia": .1, "nav": .2, "rest": .3, "peer": .2}


def _synth(beta, T=60, n=120, noise=.02, seed=0):
    rng, S = np.random.default_rng(seed), {}
    for t in pd.date_range("2000-01-31", periods=T, freq="ME"):
        P = rng.random((n, n)) * (rng.random((n, n)) < .1)
        np.fill_diagonal(P, 0)
        P /= np.maximum(P.sum(1, keepdims=True), 1e-9)
        F = pd.DataFrame(rng.normal(0, .05, (n, 4)), columns=cef.FORCES)
        y = F @ pd.Series(beta) + rng.normal(0, noise, n)
        S[t] = dict(F=F, P=P * 0, y=y, vol=pd.Series(.05, F.index), hs=pd.Series(.002, F.index), entry=t + pd.Timedelta(days=3), exit=t + pd.Timedelta(days=33))
    return S


def test_fit_recovers_planted_forces():
    b, t = cef.fit(_synth(COEF), "2000-01-01", "2010-01-01")
    assert all(abs(b[k] - COEF[k]) < .02 for k in COEF) and min(t.values()) > 5


@pytest.mark.parametrize("book", ["Q0.2", "Q0.5", "N1", "N0.25"])
def test_books_are_dollar_neutral_and_costs_are_charged(book):
    S = _synth({k: 0 for k in COEF})
    w = cef.weights(next(iter(S.values())), COEF, book)
    assert abs(w.sum()) < 1e-9 and np.isclose(w[w > 0].sum(), 1)
    o = cef.backtest(S, COEF, book, "2000-02-01", "2010-01-01")
    assert np.allclose(o.gross - o.net, o.to * (.002 + .0005) + .03 / 12)
    assert abs(cef.bt.sharpe(o["gross"], 12)) < 1.2  # pure noise


@pytest.mark.skipif(not (cef.RAW / "nav.parquet").exists(), reason="needs the WRDS pull")
def test_signals_do_not_change_when_later_data_is_loaded():
    A, B = cef.panel("2003-06-30", "2002-10-31"), cef.panel("2004-06-30", "2002-10-31")
    assert len(A) >= 6
    for t, s in A.items():
        pd.testing.assert_frame_equal(s["F"], B[t]["F"])
        assert np.allclose(s["P"], B[t]["P"]) and np.allclose(s["y"], B[t]["y"]) and np.allclose(s["vol"], B[t]["vol"])
        assert s["entry"] > t and (s["entry"] - t).days >= 3


def test_friction_reduces_turnover():
    S = _synth(COEF)
    to = {b: cef.backtest(S, COEF, b, "2000-02-01", "2010-01-01").to.mean() for b in ("Q0.2", "Q0.5", "N1", "N0.25")}
    assert to["Q0.5"] < to["Q0.2"] and to["N0.25"] < to["N1"]
