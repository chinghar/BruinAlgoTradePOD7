import numpy as np
import pandas as pd

from netspec.edge import pead, usfix

D = pd.bdate_range("2010-01-01", "2010-12-31")
LK = pd.DataFrame({"ticker": ["A", "B"], "permno": [1, 2], "sdate": pd.Timestamp("2000-01-01"), "edate": pd.Timestamp("2020-01-01")})
S = pd.DataFrame({"ticker": ["A", "B"], "statpers": pd.Timestamp("2010-04-15"), "fpi": "6", "meanest": 1.0, "fpedats": pd.Timestamp("2010-03-31")})
ACT = pd.DataFrame({"ticker": ["A", "B"], "pends": pd.Timestamp("2010-03-31"), "anndats": pd.Timestamp("2010-04-28"),
                    "anntims": "08:00:00", "actdats": pd.Timestamp("2010-04-28"), "value": 1.1})


def _split(day):
    P, R = pd.DataFrame(100., D, [1, 2]), pd.DataFrame(0., D, [1, 2])
    P.loc[day:, 1] = 50.
    return usfix.split_days(P, R)


def test_split_detected_once_and_price_moves_are_not_splits():
    x = _split(pd.Timestamp("2010-04-20"))
    assert x[1].sum() == 1 and x.loc["2010-04-20", 1] and x[2].sum() == 0
    P = pd.DataFrame({1: [100., 60., 90.]})
    assert not usfix.split_days(P, P.pct_change()).any().any()


def test_only_split_between_consensus_and_announcement_drops_event():
    assert list(usfix.drop_split_events(S, ACT, LK, _split(pd.Timestamp("2010-04-20")))["ticker"]) == ["B"]
    for later in ("2010-06-15", "2010-04-29"):  # a later split changes nothing
        a = usfix.drop_split_events(S, ACT, LK, _split(pd.Timestamp(later)))
        assert len(a) == 2 and np.allclose(pead.surprises(S, a, LK)["surp"], 0.1)
