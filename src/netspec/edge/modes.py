"""Inertia of the lowest normal modes of the coin network (reports_modes/PREREG.md)."""
import numpy as np
import pandas as pd

from . import coins

LOOK, HIST, VOL, BAND = (7, 28, 84), 84, 0.10, 0.10


def targets(M, P, k=3):
    """Coin weights decided at each day of the panel P, from bars up to that day."""
    lp = np.log(M["F"]); r = lp.diff()
    full = M["F"].notna().rolling(3 * HIST + 1, min_periods=3 * HIST + 1).sum().eq(3 * HIST + 1)
    out = {}
    for t, g in P.groupby("t").coin:
        i = lp.index.get_loc(t)
        c = [q for q in g if full.at[t, q]] if i >= 3 * HIST else []
        if len(c) < 15:
            continue
        R = r.iloc[i - 179:i + 1][c].to_numpy(); s = R.std(0)
        Z = (R - R.mean(0)) / s
        _, V = np.linalg.eigh(Z.T @ Z / len(Z))
        W = V[:, -k:] / s[:, None]
        W /= (R @ W).std(0) * 3 ** .5  # unit daily volatility
        L = lp.iloc[i - 3 * HIST:i + 1][c].to_numpy()
        pos = np.mean([np.clip((L[-1] - L[-1 - 3 * d]) @ W / d ** .5, -2, 2) for d in LOOK], axis=0) / 2
        out[t] = pd.Series(W @ pos * VOL / (k * 365) ** .5, c)
    return out


def backtest(P, tg, a, b, mult=1.0):
    """Same timing, costs and funding as coins.backtest, with given weights and a dead band."""
    prev, pc, rows = pd.Series(dtype=float), pd.Series(dtype=float), []
    for t, d in P[(P.t >= a) & (P.t <= pd.Timestamp(b)) & P.ret.notna()].groupby("t"):
        if t not in tg:
            continue
        d = d.set_index("coin"); c = pd.Series(coins.cost_of(d.dv.to_numpy(), mult), d.index)
        w, q = tg[t].reindex(d.index).fillna(0.0), prev.reindex(d.index).fillna(0.0)
        w = q.where(((w - q).abs() < BAND * w.abs().mean()) & (w != 0), w)
        gone, dead = prev[~prev.index.isin(d.index)].abs(), d.dead.astype(float)
        cost = (c * (w - q).abs()).sum() + (gone * pc.reindex(gone.index).fillna(0.0013 * mult)).sum() + (0.01 * w.abs() * dead).sum()
        g = w.abs().sum()
        rows.append((t, (w * d.ret).sum(), -(w * d.paid).sum(), cost, (w - q).abs().sum() + gone.sum(), g, w.sum(), (w != 0).sum(), w.abs().max() / max(g, 1e-12), len(d)))
        prev, pc = (w * (1 + d.ret) * (1 - dead)).loc[lambda z: z != 0], c
    o = pd.DataFrame(rows, columns="t price fund cost to lev netexp held maxw n".split()).set_index("t")
    o["net"] = o.price + o.fund - o.cost
    return o
