import numpy as np
import pandas as pd

from netspec.edge import abroad as a


def _data(T=120, n=60, seed=0, teach=("JPN", "GBR", "KOR"), k=.02):
    """Characteristic 0 predicts next month's return, but only in the `teach` countries."""
    rng = np.random.default_rng(seed); rows, Xs = [], []
    for c in ("AUS", "JPN", "GBR", "KOR"):
        for i, t in enumerate(pd.date_range("1995-01-31", periods=T, freq="ME")):
            X = rng.integers(-100, 101, (n, len(a.CHARS))).astype("int8")
            y = rng.normal(0, .06, n) + (k * X[:, 0] / 100 if c in teach else 0)
            rows.append(pd.DataFrame({"id": np.arange(n) + 1000 * ("AUS JPN GBR KOR".split().index(c)), "excntry": c, "eom": t, "size_grp": "large", "y": y, "ind": [str(1010 + 10 * (j % 3)) for j in range(n)], "raw_me": rng.uniform(1, 9, n),
                                      "raw_dolvol_126d": 5e7, "raw_rvol_252d": .013, "raw_beta_60m": rng.normal(1, .2, n), "raw_ret_12_1": rng.normal(0, .2, n), "raw_be_me": rng.uniform(.2, 2, n)})); Xs.append(X)
    U, X = pd.concat(rows, ignore_index=True), np.vstack(Xs); o = np.lexsort((U.id, U.eom)); U, X = U.iloc[o].reset_index(drop=True), X[o]
    U["s"] = np.float32(.06); U["m"] = U.eom.dt.year * 12 + U.eom.dt.month - 1
    return U, X


def test_home_country_does_not_teach_itself():
    U, X = _data(teach=("AUS",)); M = a.moments(U, X, a.outcomes(U, 1)[:, None]); out = a.betas(*M, 2003, 1, .01); inn = a.betas(*M, 2003, 1, .01, home_out=False)
    assert abs(out["AUS"][0, 0]) < .3 * out["JPN"][0, 0] and inn["AUS"][0, 0] > .5 * out["JPN"][0, 0]


def test_forecasts_do_not_see_later_returns_and_outcomes_cover_h_months():
    U, X = _data(); V = U.copy(); V.loc[V.eom >= "2002-01-01", "y"] = .3
    f = [a.forecasts(D, X, a.moments(D, X, np.column_stack([a.outcomes(D, 1), a.outcomes(D, 3)])), [1, 3], .01, 2000, 2003) for D in (U, V)]
    k = ((U.eom < "2003-01-01") & (U.eom >= "2000-01-01")).to_numpy(); assert np.allclose(f[0][k], f[1][k], atol=1e-7) and np.isnan(f[0][(U.eom < "2000-01-01").to_numpy()]).all()
    g = U.y.groupby([U.m, U.excntry]).transform("mean"); y = a.outcomes(U, 3); r = U[U.id == 5].set_index("m"); m = 1996 * 12
    raw = np.mean([U.y[(U.id == 5) & (U.m == m + h)].iloc[0] - g[(U.id == 5) & (U.m == m + h)].iloc[0] for h in range(3)]); assert np.isclose(y[(U.id == 5) & (U.m == m)][0], raw / .06 * 3 ** .5, atol=1e-4)


def test_book_respects_limits_and_pays_on_a_planted_signal():
    U, X = _data(); f = a.forecasts(U, X, a.moments(U, X, a.outcomes(U, 1)[:, None]), [1], .01, 2001, 2004)[:, 0]; B = a.exposures(U); FR = a.factor_returns(U, B)
    o = a.backtest(U, f, B, FR, 1.5, 2001 * 12 + 1, 2004 * 12 + 11, risk=20., cap=.02); z = a.backtest(U, f, B, FR, 1.5, 2001 * 12 + 1, 2004 * 12 + 11, 3.0, risk=20., cap=.02)
    assert o.maxw.max() <= .02 + 1e-9 and o.net.mean() > z.net.mean() and o.net.mean() / o.net.std() * 12 ** .5 > 1.5 and np.allclose(o.net, o.gross - o.cost - o.borrow)


def test_witness_needs_agreement_and_calibration_uses_only_the_past():
    assert np.allclose(a.witness(np.array([2., 2., -3.]), np.array([1., -1., -5.])), [1, 0, -3])
    U, X = _data(); f = a.forecasts(U, X, a.moments(U, X, a.outcomes(U, 1)[:, None]), [1], .01, 2000, 2004)[:, 0]; V = U.copy(); V.loc[V.eom >= "2002-01-01", "y"] *= -1
    (p, k), (q, z) = a.calibrate(U, f), a.calibrate(V, f); i = (U.eom < "2003-01-01").to_numpy() & np.isfinite(f)
    assert np.allclose(p[i], q[i]) and k[2000] == .5 and z[2004] < k[2004]
