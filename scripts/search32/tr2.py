"""Extreme negative funding, counted properly: shorts losing against shorts winning. Returns against the market from one bar after the signal, price and funding apart, t by non-overlapping 3-day blocks that hold data, by half-year, with the number of separate episodes. 2020-2022 only."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): from tr1 import *
K = 9; pr_ = R.sub(m, axis=0).shift(-2).rolling(K).sum().shift(-(K - 1)); fu_ = -F.fillna(0).shift(-2).rolling(K).sum().shift(-(K - 1)); iy = pd.to_datetime(T, unit="ms"); hy = pd.Series([f"{a % 100}{'a' if b < 7 else 'b'}" for a, b in zip(iy.year, iy.month)], T)
def cell(M, lab, sg=1):
    M = (M & L); a = pr_.where(M).stack().dropna(); b_ = fu_.where(M).stack().reindex(a.index)
    if len(a) < 20: print(f"{lab:58s} n {len(a)}"); return
    bl = a.index.get_level_values(0) // (H8 * K); q = ((a + b_) * sg).groupby(bl).mean(); qp = (a * sg).groupby(bl).mean(); ep = (M & ~M.shift(1, fill_value=False).rolling(K, min_periods=1).max().astype(bool)).sum().sum(); h_ = ((a + b_) * sg).groupby(hy.reindex(a.index.get_level_values(0)).to_numpy()).mean() * 100
    print(f"{lab:58s} n {len(a):5d} episodes {ep:4d} blocks {len(q):3d} coins {M.any().sum():3d} | price {a.mean() * sg * 100:+6.2f}% (t {qp.mean() / qp.std() * len(qp) ** .5:+.1f}) with funding {(a + b_).mean() * sg * 100:+6.2f}% (t {q.mean() / q.std() * len(q) ** .5:+.1f}) median {((a + b_) * sg).median() * 100:+.1f}% | by half-year " + " ".join(f"{k} {v:+.1f}" for k, v in h_.items()))
f1 = fx
for d_ in (3, 10, 30):
    g = (lp - entry(d_)) / (sd * (3 * d_) ** .5); print(f"== 3-day move from one bar later; entry memory {d_} days")
    for a, b_ in ((-1, -.005), (-.005, -.002), (-.002, -.001), (-.001, -.0005)):
        for nm, M, sg in (("shorts losing badly (gain > 1)", g > 1, 1), ("shorts losing (0.3 to 1)", (g > .3) & (g <= 1), 1), ("near entry", g.abs() <= .3, 1), ("shorts winning (< -0.3)", g < -.3, 1)): cell((f1 > a) & (f1 <= b_) & M, f"  funding {a * 100:+.2f} to {b_ * 100:+.2f}%, {nm}", sg)
print("== mirror: crowded longs"); g = (lp - entry(10)) / (sd * 30 ** .5)
for a, b_ in ((.001, .002), (.002, 1)):
    for nm, M in (("longs losing (< -0.3)", g < -.3), ("near entry", g.abs() <= .3), ("longs winning (0.3 to 1)", (g > .3) & (g <= 1)), ("longs winning big (> 1)", g > 1)): cell((f1 > a) & (f1 <= b_) & M, f"  funding {a * 100:+.2f} to {b_ * 100:+.2f}%, {nm}")
