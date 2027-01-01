"""Monthly stock characteristics from the panel (all use months <= t), cross-sectionally ranked to [-0.5, 0.5]."""
import numpy as np
import pandas as pd

from . import stocks


def raw(p):
    W = {c: stocks.wide(p, c) for c in ["ret", "r5", "maxret", "minret", "vold", "illiq", "turn", "me", "prc", "zero", "dvol"]}
    R = W["ret"]
    lr = np.log1p(R)
    cs = lambda a, b: lr.rolling(b - a + 1, min_periods=b - a + 1).sum().shift(a)  # months t-b..t-a
    seas_n = sum(R.shift(12 * k - 1).notna() for k in range(1, 11)).replace(0, np.nan)
    f = {
        "rev1": R, "rev_w": W["r5"], "r_mid": (1 + R) / (1 + W["r5"]) - 1,
        "mom2_6": cs(1, 5), "mom7_12": cs(6, 11), "mom12_1": cs(1, 11), "mom36_13": cs(12, 35),
        "seas": sum(R.shift(12 * k - 1).fillna(0) for k in range(1, 11)) / seas_n,
        "maxret": W["maxret"], "minret": W["minret"], "vold": W["vold"],
        "vol_chg": W["vold"] / W["vold"].rolling(12, min_periods=6).mean(),
        "illiq": np.log(W["illiq"]), "turn": np.log(W["turn"]),
        "turn_chg": W["turn"] / W["turn"].rolling(12, min_periods=6).mean(),
        "size": np.log(W["me"]), "prc": np.log(W["prc"]), "zero": W["zero"],
        "hi52": W["prc"] / W["prc"].rolling(12, min_periods=12).max(),
    }
    return f, W


def ranked(f, elig):
    """Stack ranked features over eligible stock-months -> long frame indexed (month, permno)."""
    cols = {}
    for k, v in f.items():
        v = v.where(elig)
        cols[k] = (v.rank(axis=1, pct=True) - 0.5).stack(future_stack=True)
    X = pd.DataFrame(cols)
    X = X[elig.stack(future_stack=True).reindex(X.index).fillna(False).values]
    return X.fillna(0.0)
