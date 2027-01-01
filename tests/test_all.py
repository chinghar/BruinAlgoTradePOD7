import importlib.util
import numpy as np, pandas as pd
from netspec.edge import seal

s = importlib.util.spec_from_file_location("all_run", seal.ROOT / "scripts/all/run.py"); r = importlib.util.module_from_spec(s); s.loader.exec_module(r)


def test_combine_weights_and_live_dates(tmp_path, monkeypatch):
    m = pd.date_range("2013-01-01", "2024-12-31", freq="ME"); g = np.random.default_rng(0); monkeypatch.setattr(r, "OUT", tmp_path)
    for n, sd in (("funds", .02), ("world", .04), ("coins", .05)):
        pd.DataFrame({"net": g.normal(0, sd, 144), "stress": 0.0}, index=m.rename("month")).to_csv(tmp_path / f"late_{n}.csv")
    k = pd.Series({"funds": 1 / (.02 * 12 ** .5), "world": 1 / (.04 * 12 ** .5), "coins": 1 / (.05 * 12 ** .5)})
    X, P = r.combine(["funds", "world", "coins"], "net", k)
    assert X.coins[:"2022"].isna().all() and X.coins["2023":].notna().all()
    assert np.isclose(P.iloc[0], .1 * (X.funds.iloc[0] + X.world.iloc[0]) / 2 ** .5) and np.isclose(P.iloc[-1], .1 * X.iloc[-1].sum() / 3 ** .5)
    assert .08 < P.std() * 12 ** .5 < .12


def test_every_registered_idea_is_listed():
    assert len(r.ALL) == 17 and not set(r.READ) & set(r.FRESH)
