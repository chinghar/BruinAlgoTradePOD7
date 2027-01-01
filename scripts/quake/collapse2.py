"""One cooling law for three markets? Mispricing of second-month straddles by days since a four-sd day, fitted with one exponential, and by size of the shock. Description after the test; no trade is chosen here. Usage: collapse2.py"""
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import run2
from netspec.edge import quake as q

NAMES = {0: "US common", 1: "Europe", 2: "US others"}; DAYS = [(0, 1), (2, 2), (3, 3), (4, 5), (6, 7), (8, 10), (11, 14), (15, 20), (21, 28), (29, 40), (41, 60)]; SIZE = [(0, .05), (.05, .2), (.2, .5), (.5, .8), (.8, 1.1), (1.1, 1.5), (1.5, 9)]


def curve(z, col, bins):
    """Mean by bin with Newey-West-free standard errors across expiry cycles (each cycle one observation)."""
    o = []
    for a, b in bins:
        k = z[col].between(a, b) if col == "last" else (z[col] >= a) & (z[col] < b); m = z[k].assign(ex=z["div"] - z["drv"]).groupby("fri")[["dy", "div", "drv", "ex"]].mean(); x = float(z.loc[k, col].astype(float).mean()); o.append([x, *m.mean(), *(m.std() / len(m) ** .5), int(k.sum())])
    return pd.DataFrame(o, columns=["x", "straddle", "priced", "comes", "excess", "se straddle", "se priced", "se comes", "se excess", "n"]).astype(float)


def fit(c, shape="cooling", what="straddle", sign=1):
    """Straddle return after x days = level - depth * m(x / time), weighted by the errors. cooling: m = exp(-u), one rate; aftershock: m = 1 / (1 + u), Omori's law."""
    m = {"cooling": lambda u: np.exp(-u), "aftershock": lambda u: 1 / (1 + u)}[shape]; g = lambda p: (sign * c[what] - p[2] + p[0] * m(c.x / p[1])) / c["se " + what]; r = least_squares(g, [.06, 12., .005], x_scale=[.01, 5, .01]); s = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac))); return dict(depth=r.x[0], depth_se=s[0], days=r.x[1], days_se=s[1], level=r.x[2], level_se=s[2], chi2=float(2 * r.cost), points=len(c))


if __name__ == "__main__":
    Z = run2.load("repaired"); o = {}
    for lab, (a, b) in {"2006-2012": (2006, 2012), "2013-2024": (2013, 2024)}.items():
        Y = Z[Z.fri.dt.year.between(a, b)].copy(); t = Y["T"]; c = lambda v: q.centred(v, t); Y["dy"], hot = c(Y.y.clip(-1, 2)), Y.groupby("T").h252.transform(lambda x: np.floor(x.rank(pct=True, method="first") * 9.999)); like = lambda x: x - x.groupby([t, hot]).transform("mean"); Y["div"], Y["drv"] = like(Y.iv), like(Y.rv); S = {}
        for g, nm in NAMES.items():
            z = Y[Y.g == g]; L, K = curve(z, "last", DAYS), curve(z, "shock", SIZE); S[nm] = f = fit(L); o[f"{lab} {nm}"] = {"days": L.to_dict("list"), "size": K.to_dict("list"), "fit": f, "aftershock": fit(L, "aftershock"), "excess": fit(L, what="excess", sign=-1)}; print("   Omori shape: chi2", round(o[f"{lab} {nm}"]["aftershock"]["chi2"], 1), "days", round(o[f"{lab} {nm}"]["aftershock"]["days"], 1)); print(lab, nm, {k: round(v, 3) for k, v in f.items()}); print(pd.concat([L[["x", "straddle", "se straddle", "priced", "comes"]].round(3), K[["x", "straddle", "se straddle", "priced", "comes"]].round(3).add_prefix("size ")], axis=1).to_string())
        d = np.array([S[n]["days"] for n in S]), np.array([S[n]["days_se"] for n in S]); w = 1 / d[1] ** 2; m = (w * d[0]).sum() / w.sum(); e = ((d[0] - m) ** 2 * w).sum(); print(lab, "one time constant for all:", m.round(1), "+-", round(w.sum() ** -.5, 1), "chi2 of equality", e.round(2), "on 2"); o[f"{lab} all"] = dict(days=m, se=w.sum() ** -.5, chi2=e)
    json.dump(o, open(run2.OUT / "collapse2.json", "w"), indent=1, default=float)
    C = {k: pd.DataFrame(v["days"]) for k, v in o.items() if "days" in v and "fit" in v}; A = pd.concat(C.values(), ignore_index=True); J = fit(A); E = fit(A, what="excess", sign=-1); o["joint"], o["joint excess"] = J, E; print("one curve for all six:", {k: round(float(v), 3) for k, v in J.items()}); print("excess of priced over coming volatility:", {k: round(float(v), 3) for k, v in E.items()}); print({k: {a: round(float(b), 3) for a, b in v["excess"].items()} for k, v in o.items() if "fit" in v}); json.dump(o, open(run2.OUT / "collapse2.json", "w"), indent=1, default=float)
