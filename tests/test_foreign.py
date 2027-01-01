import numpy as np, pandas as pd
from netspec.edge import engine2 as e, foreign as f


def world(tmp, seed=0, stocks=60, days=520):
    """Two European markets with one split, one dividend, one holiday on which old prices are repeated, and a second listing that trades less."""
    r = np.random.default_rng(seed); D = pd.bdate_range("2018-01-01", periods=days); out = []
    for n, loc in enumerate(("FIN", "DNK")):
        N, Y = r.normal(0, .01, (days, stocks)), r.normal(0, .01, (days, stocks)); hol = 300 + 10 * n; N[hol] = Y[hol] = 0; C = 200 * np.cumprod((1 + N) * (1 + Y), 0); O = C / (1 + Y); aj = np.ones((days, stocks)); tr = aj.copy()
        aj[:400, 0] = 2.0; tr[200:, 1] = 1.05; raw = C.copy(); raw[:, 1] = C[:, 1] / tr[:, 1]; raw[:400, 0] *= 2; op = O.copy(); op[:, 1] = O[:, 1] / tr[:, 1]; op[:400, 0] *= 2
        for i in range(stocks):
            for iid, v in (("01W", 3e6), ("02W", 1e5)):
                x = pd.DataFrame({"gvkey": f"{n}{i:05d}", "iid": iid, "date": D, "open": op[:, i], "prc": raw[:, i], "hi": 0.0, "lo": 0.0, "aj": aj[:, i], "tr": tr[:, i], "vol": v, "sho": 1e8, "exchg": 1, "prcstd": 10}); x.loc[hol, ["open", "vol", "prcstd"]] = [np.nan, 0, 5]; x.loc[:59, "open"] = np.nan; out.append((loc, x, N, Y))
    for loc in ("FIN", "DNK"):
        d = pd.concat([x for l, x, *_ in out if l == loc])
        for y in (2018, 2019): d[d.date.dt.year == y].to_parquet(tmp / f"{loc}_{y}.parquet")
    pd.DataFrame({"gvkey": sorted({x.gvkey[0] for _, x, *_ in out}), "sic": "2000"}).to_parquet(tmp / "sic.parquet"); return D, out[0][2], out[0][3]


def test_panel_handles_split_dividend_holiday_and_second_listing(tmp_path, monkeypatch):
    D, N, Y = world(tmp_path); monkeypatch.setattr(f, "RAW", tmp_path); monkeypatch.setitem(f.MARKET, "EUR", ["FIN", "DNK"]); P = f.load("EUR", 2018, 2019)
    assert D[300] not in P["days"] and D[310] not in P["days"] and len(P["ids"]) == 120 and P["days"][0] >= D[60] and P["ok"].iloc[-1].all()
    for i in (0, 1, 2):  # split, dividend, plain
        k = P["days"].get_indexer(D[[200, 399, 400, 450]]); assert np.allclose(P["night"].iloc[k, i], N[[200, 399, 400, 450], i], atol=1e-5) and np.allclose(P["day"].iloc[k, i], Y[[200, 399, 400, 450], i], atol=1e-5)
    E = f.exposures(P); assert np.isfinite(f.factor_returns(P, E)["day"][-50:]).all() and (E[-1, :, -2:].sum(1) == 1).all()


def test_teaching_from_elsewhere_moves_the_forecast_and_fades(tmp_path, monkeypatch):
    world(tmp_path); monkeypatch.setattr(f, "RAW", tmp_path); monkeypatch.setitem(f.MARKET, "EUR", ["FIN", "DNK"]); P = f.load("EUR", 2018, 2019); S = e.vols(P); I = np.eye(10) * 1e5
    C = {(k, j): (I, np.r_[1e4, np.zeros(9)], 1e5) for k in ("night", "day") for j in range(2018 * 4, 2020 * 4)}; B = {n: e.forecasts(P, S, None, 2019, 2019, (10,), prior=C, n0=n)[1] for n in (1e6, 1.0)}
    assert abs(B[1e6][10, "night", 8079][0] - .1) < .02 and abs(B[1.0][10, "night", 8079][0]) < .05
