"""Audits of the foreign pass on 2020-2024: fills at New York prices for Canadian stocks listed in both places; signals one day late; no US teaching; one-day states only or without them. Usage: audit.py MARKET"""
import pickle, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd, abroad as a, run
from netspec.edge import engine as g, engine2 as e, foreign as f

m = sys.argv[1]; P = f.load(m, 2018, 2024); S = e.vols(P); C = pickle.load(open(run.TMP / "us_sums.pkl", "rb")); E = f.exposures(P); R = f.factor_returns(P, E); D = P["days"]; s = D[D.searchsorted(pd.Timestamp("2020-01-01")) - 5]
fc = lambda c, P=P: {k: v.astype(float) for k, v in e.forecasts(P, S, None, 2019, 2024, (a.H,), prior=c)[0][a.H].items()}
bk = lambda F, P=P: g.backtest(P, F, S, E, R, s, "2024-12-31", 1.5, .005, a.RISK, plan=(a.TOLD, .01)).loc["2020-01-01":]; O = {}; F = fc(C)
O["as run"] = bk(F); O["one day late"] = bk({k: np.vstack([np.full((1, v.shape[1]), np.nan), np.where(P["ok"].to_numpy()[1:], v[:-1], np.nan)]) for k, v in F.items()}); O["home data only"] = bk(fc(None))
if m == "CAN":
    d = pd.read_parquet(f.RAW / "canada_both.parquet"); z = lambda c: d.pivot(index="date", columns="gvkey", values=c).reindex(index=D, columns=P["ids"]); eo, ec = z("e_open"), z("e_prc"); both = eo.notna() & ec.notna(); keep = both.sum() > 500; hit = lambda x: np.where(keep & both, x, np.nan)
    G = {k: hit(v) for k, v in F.items()}; O["stocks listed twice, Toronto prices"] = bk(G)
    x, y = eo.where(both, 0.0), ec.where(both, 0.0)  # log price in Toronto minus New York
    Q = dict(P, night=(1 + P["night"]) * np.exp(-(x - y.shift().fillna(0))) - 1, day=(1 + P["day"]) * np.exp(-(y - x)) - 1); O["stocks listed twice, New York prices"] = bk(G, Q)
sh = lambda v: v.mean() / v.std() * 252 ** .5 if v.std() > 0 else 0
print(pd.DataFrame({k: dict(gross=sh(o.gross), net=sh(o.net), edge=o.gross.sum() / o.to.sum() * 1e4, turnover=o.to.mean(), held=o.held.mean()) for k, o in O.items()}).T.round(3).assign(market=m).to_string()); pickle.dump(O, open(run.OUT / f"audit_{m}.pkl", "wb"))
