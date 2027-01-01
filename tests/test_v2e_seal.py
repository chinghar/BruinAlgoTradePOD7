import pandas as pd
import pytest

from netspec.edge import seal, data


def test_kf_drops_sealed_rows():
    d = data.kf("F-F_Research_Data_Factors")
    assert not ((d.index >= seal.LO) & (d.index <= seal.HI)).any()
    assert d.index.min() < seal.LO and d.index.max() > seal.HI


@pytest.mark.parametrize("y0,y1", [(1973, 1973), (1970, 1975), (1996, 1998), (1990, 2000)])
def test_crsp_refuses_sealed_years(y0, y1):
    with pytest.raises(seal.SealError):
        data.crsp_daily(y0, y1)


def test_check_edges():
    seal.check("1972-12-31", "1972-12-31")
    seal.check("1997-01-01", "2024-12-31")
    for a, b in [("1972-12-31", "1973-01-01"), ("1996-12-31", "1997-01-02"), ("1960-01-01", "2020-01-01")]:
        with pytest.raises(seal.SealError):
            seal.check(a, b)


def test_confirm_needs_committed_doc():
    with pytest.raises(seal.SealError):
        with seal.confirm_run(99):
            pass
    assert not seal.is_open()
