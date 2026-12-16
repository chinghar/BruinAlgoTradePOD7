"""E2: the v2 split guard checks both ends and refuses VAL and HOLDOUT dates unless that split is open."""
import pytest

from netspec import guard


@pytest.mark.parametrize("start,end", [
    ("2015-01-02", "2015-03-31"),   # VAL
    ("2010-01-01", "2015-01-02"),   # end in VAL
    ("2024-01-01", "2024-12-31"),   # VAL
    ("1990-01-01", "1995-12-31"),   # HOLDOUT
    ("1996-12-31", "2000-01-01"),   # start in HOLDOUT
    ("1970-01-01", "2014-12-31"),   # start in HOLDOUT warm-up
    ("2014-01-01", "2013-01-01"),   # reversed
])
def test_dev_refuses_val_and_holdout(start, end):
    assert guard.open_split() == "dev"
    with pytest.raises(ValueError):
        guard.check(start, end)


def test_dev_allows_dev():
    guard.check("1997-01-01", "2014-12-31")
    guard.check("2003-05-01", "2003-05-01")


def test_val_needs_fresh_lock_and_refuses_holdout(tmp_path):
    with guard.open_val(1, {"why": "test"}, lock_dir=tmp_path):
        guard.check("2015-01-02", "2024-12-31")
        guard.check("2013-01-02", "2015-01-02")
        for a, b in [("1990-01-01", "1990-12-31"), ("2012-06-01", "2015-01-02"), ("2015-01-01", "2025-01-02")]:
            with pytest.raises(ValueError):
                guard.check(a, b)
        from podseven import assert_in_sample
        assert_in_sample("2024-12-31")  # v1 helpers unsealed only inside the look
    assert guard.open_split() == "dev"
    with pytest.raises(ValueError):
        guard.check("2015-01-02", "2015-02-02")
    with pytest.raises(FileExistsError):  # a look can never be repeated
        with guard.open_val(1, {}, lock_dir=tmp_path):
            pass
    with pytest.raises(ValueError):
        with guard.open_val(4, {}, lock_dir=tmp_path):
            pass
    assert (tmp_path / "val_look_1.lock").exists()


def test_holdout_needs_lock_and_refuses_val(tmp_path):
    with guard.open_holdout({}, lock_dir=tmp_path):
        guard.check("1970-01-01", "1996-12-31")
        for a, b in [("1996-06-01", "1997-01-02"), ("2015-01-02", "2015-02-02"), ("2000-01-03", "2000-02-02")]:
            with pytest.raises(ValueError):
                guard.check(a, b)
    with pytest.raises(FileExistsError):
        with guard.open_holdout({}, lock_dir=tmp_path):
            pass
    assert guard.open_split() == "dev"
