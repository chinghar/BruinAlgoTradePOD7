"""Calendar positions for a daily index. pos[t] = exposure held over day t, known before day t opens."""
import numpy as np
import pandas as pd


def tom_position(idx, before, after):
    """1 on the last `before` trading days of each month and the first `after` of the next, else 0.

    Uses only the trading calendar (month boundaries), which is known in advance."""
    idx = pd.DatetimeIndex(idx)
    s = pd.Series(1, index=idx)
    ym = idx.year * 12 + idx.month
    first = s.groupby(ym).cumsum().values            # 1 = first trading day of month
    last = s[::-1].groupby(ym[::-1]).cumsum()[::-1].values  # 1 = last trading day of month
    return pd.Series(((first <= after) | (last <= before)).astype(float), index=idx)


def preholiday_position(idx):
    """1 on trading days followed by a non-weekend market closure (gap of >1 weekday)."""
    idx = pd.DatetimeIndex(idx)
    nxt = idx[1:]
    gap = np.busday_count(idx[:-1].values.astype("M8[D]"), nxt.values.astype("M8[D]"))
    p = np.r_[(gap > 1).astype(float), 0.0]
    return pd.Series(p, index=idx)


def daily_strategy(pos, mkt_ex, rf, bps):
    """Excess return of holding `pos` x market (rest in cash); cost on each change of position."""
    pos = pos.reindex(mkt_ex.index).fillna(0.0)
    to = pos.diff().abs().fillna(pos.abs())
    ex = pos * mkt_ex - to * bps / 1e4
    return pd.DataFrame({"ex": ex, "pos": pos, "turnover": to})
