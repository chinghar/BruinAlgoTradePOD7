"""What drives the coin ceiling? Every feature alone as a relative book (rank, volatility-scaled, 3-day smoothing), entry one bar later, 2020-10 to 2022. Price part and funding part apart. Then the learner without each group of features."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
src = open("scratch/cc1.py").read().split("for h in [int(a)")[0]; exec(src)
E = np.exp(R) - 1; A0 = pd.Timestamp("2020-10-01").value // 10 ** 6; half = lambda z: " ".join(f"{v:+.1f}" for v in z.groupby([z.index.year, (z.index.month > 6) + 1]).apply(s))
def book(x, h=9, lag=1):
    w = rk(x.where(L).rank(axis=1, pct=True)) / sd; w = rk(w.where(L)).fillna(0).rolling(h, min_periods=1).mean(); w = w.div(w.abs().sum(axis=1), axis=0).shift(lag).fillna(0); w = w[w.index >= A0]
    p = (w.shift(1) * E.reindex(w.index)).sum(axis=1); u = -(w.shift(1) * F.reindex(w.index).fillna(0)).sum(axis=1); c = (w.diff().abs() * cost.reindex(w.index).fillna(13e-4)).sum(axis=1).shift(1).fillna(0); i = pd.to_datetime(w.index, unit="ms"); return [a.set_axis(i) for a in (p, u, c)] + [w]
if __name__ == "__main__":
    rows = []
    for k, x in f.items():
        if k.startswith("mk") or k == "hour": continue
        p, u, c, w = book(x); g = p + u; sg = np.sign(g.mean()); rows.append((abs(s(g)), f"{k:4s} {'+' if sg > 0 else '-'} gross {s(g) * sg:+.2f} net {s(g * sg - c):+.2f} price {s(p) * sg:+.2f} funding a year {u.mean() * sg * 1095:+.1%} price a year {p.mean() * sg * 1095:+.1%} turn {w.diff().abs().sum(axis=1).mean() * 3:.2f} net by half-year {half(g * sg - c)}"))
    print("\n".join(r for _, r in sorted(rows, reverse=True)[:26]))
