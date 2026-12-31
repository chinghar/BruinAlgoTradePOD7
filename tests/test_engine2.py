import importlib.util
import numpy as np, pandas as pd
from netspec.edge import engine as g, engine2 as e, seal

sp = importlib.util.spec_from_file_location("t1", seal.ROOT / "tests/test_engine.py"); t1 = importlib.util.module_from_spec(sp); sp.loader.exec_module(t1)


def run(w):
    P = g.panel(*w); _, S = g.states(P); F, B, _ = e.forecasts(P, S, None, 2006, 2006, (1, 3)); E = g.exposures(P); return P, F, g.backtest(P, F[3], S, E, g.factor_returns(P, E), "2006-01-01", "2006-08-30")


def test_profit_when_planted_and_forecast_uses_only_the_past():
    w = t1.world(.12); P, F, o = run(w); assert t1.sr(o.net) > 3
    cut = 600; q = [x.copy() if isinstance(x, pd.DataFrame) else x for x in w]; k = np.random.default_rng(3).uniform(.9, 1.1, q[0].iloc[cut + 1:].shape)
    q[1].iloc[cut] *= 1.07; q[2].iloc[cut] = (1 + q[2].iloc[cut]) * 1.07 - 1
    for i in (0, 1, 2): q[i].iloc[cut + 1:] = q[i].iloc[cut + 1:] * k + (.01 if i == 2 else 0)
    P2, F2, o2 = run(q); z = np.nan_to_num
    for h in (1, 3):
        assert np.allclose(z(F[h]["night"][:cut + 1]), z(F2[h]["night"][:cut + 1])) and np.allclose(z(F[h]["day"][:cut]), z(F2[h]["day"][:cut])) and not np.allclose(z(F[h]["day"][cut]), z(F2[h]["day"][cut]))


def test_one_day_state_is_the_last_known_return():
    w = t1.world(.12); P = g.panel(*w); ok = P["ok"]; t = 500; r = lambda k: P[k].sub(P[k].where(ok).mean(axis=1), axis=0)
    for book, dl in (("night", 1), ("day", 0)):
        X, T, I = e.rows(P, None, book); m = T == t; assert np.sign(X[m, 0]).tolist() == np.sign(r("night").iloc[t].to_numpy()[I[m]]).tolist() and np.sign(X[m, 5]).tolist() == np.sign(r("day").iloc[t - dl].to_numpy()[I[m]]).tolist()
