"""Backtest and statistics. Weights at row t are held from close t to close t+1 (decided with data <= t)."""
import json
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import seal

TRIALS = seal.ROOT / "reports_v2" / "trials.jsonl"


def run(w, r, bps=10.0, cash=None):
    """w, r: aligned frames (dates x assets). Returns frame with gross, cost, net, turnover per period.

    Return over (t, t+1] = sum_i w[t, i] * r[t+1, i] (+ cash rate on 1 - sum w if `cash` given).
    Turnover at t = sum |w[t] - drifted w[t-1]|, one-way cost bps per unit traded."""
    w = w.reindex(columns=r.columns).fillna(0.0)
    r = r.reindex(w.index).fillna(0.0)
    rn = r.shift(-1).fillna(0.0)  # return realised over the next period
    gross = (w * rn).sum(1)
    if cash is not None:
        gross = gross + (1 - w.sum(1)) * cash.reindex(w.index).shift(-1).fillna(0.0)
    drift = w.shift(1).fillna(0.0) * (1 + r)
    tot = (1 + (w.shift(1).fillna(0.0) * r).sum(1)).replace(0, np.nan)
    drift = drift.div(tot, axis=0).fillna(0.0)
    to = (w - drift).abs().sum(1)
    cost = to * bps / 1e4
    out = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": to})
    out.index = r.index.to_series().shift(-1).reindex(w.index).values  # label by realisation date
    return out.iloc[:-1]


def sharpe(x, ppy):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if x.std() > 0 else np.nan


def alpha(y, X, lags):
    """OLS of y on X (+const) with Newey-West SE. Returns (alpha per period, t, betas)."""
    d = pd.concat([pd.Series(y, name="y"), X], axis=1).dropna()
    m = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params["const"]), float(m.tvalues["const"]), m.params.drop("const").round(3).to_dict()


def commit():
    return subprocess.run(["git", "-C", str(seal.ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def log(entry):
    """Append one trial (or one grid summary) to reports_v2/trials.jsonl."""
    e = {"phase": "edge", "utc": datetime.now(timezone.utc).isoformat(), "commit": commit(), **entry}
    with open(TRIALS, "a") as f:
        f.write(json.dumps(e, default=float) + "\n")
    return e
