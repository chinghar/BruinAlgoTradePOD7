"""Net Sharpe by size of the book under four impact models, central fees, $1 minimum per order (reports_engine2/CHECKS.md). Usage: capacity.py PERIOD [switches]"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebuild as rb, costs as c

SIZES = (1e5, 2e5, 3e5, 5e5, 1e6, 2e6, 3e6, 1e7, 5e7)
# Goyal, Jegadeesh and Wu (2025), tables 3 and 5, model B: percent, per root of the share of daily volume; constant and slope on yearly volatility, at the close and at the open
GJW = {"NYSE large": ((.16, .99), (.86, 1.51)), "NYSE small": ((.20, 1.29), (1.05, 1.49)), "Nasdaq large": ((.67, .99), (6.01, 1.51))}
MODELS = {"none": lambda q, s, two: 0 * q, "linear": lambda q, s, two: 2.35e-2 * q * (2 if two else 1), "square root, light": lambda q, s, two: (1.0 if two else .5) * s * np.sqrt(q), "square root, central": lambda q, s, two: (2.0 if two else 1.0) * s * np.sqrt(q)} | {n: (lambda q, s, two, g=g: (g[two][0] + g[two][1] * np.clip(s * 252 ** .5, .1, 2)) / 100 * np.sqrt(q)) for n, g in GJW.items()}
period, sw = sys.argv[1], sorted(sys.argv[2:]); Z = {m: pickle.load(open(rb.OUT / f"{'_'.join([period, m, *sw])}.pkl", "rb")) for m in rb.GROUPS}; k = .10 / (pd.concat([z["daily"] for z in Z.values()]).groupby(level=0).sum().net.std() * 252 ** .5); fee, share, *_, ln, st, tax = c.CASES["central"]; cost = {(n, s): [] for n in MODELS for s in SIZES}; base, count = [], {s: 0 for s in SIZES}
for m, z in Z.items():
    D, sd, adv, tick, dv = c.facts(m, period, "listing" in sw); ts = np.array([x[0] for x in z["trades"]]); C, O, W = (np.stack([x[i] for x in z["trades"]]).astype(float) * k for i in (1, 2, 3)); base.append(pd.Series(z["daily"].gross.to_numpy() * k - ln / 252 * W.clip(0).sum(1) + st / 252 * W.clip(max=0).sum(1) - tax * (W.clip(0) * dv[ts]).sum(1), D[ts]))
    for w, j, two in ((np.abs(C), ts - 1, False), (np.abs(O), ts, True)):
        s = np.nan_to_num(sd[j], nan=.02)
        for a in SIZES:
            v = w * a; on = v > 100; count[a] += on.sum() / len(ts); f = (np.where(on, np.maximum(fee / 1e4 * v, 1.0), 0).sum(1) + (share * tick[j] * v).sum(1)) / a
            for n, g in MODELS.items():
                cost[n, a].append(pd.Series(f + (w * g(v / adv[j], s, two)).sum(1), D[ts]))
b = pd.concat(base).groupby(level=0).sum(); low = lambda x: min(c.sh(x), c.sh(c.month(x), 12)); R = pd.DataFrame({n: {f"${a:,.0f}": round(low(b - pd.concat(cost[n, a]).groupby(level=0).sum()), 2) for a in SIZES} for n in MODELS}); R["orders a day"] = [round(count[a]) for a in SIZES]
print(period, sw or "as the original", "net Sharpe, lower of daily and monthly"); print(R.to_string()); R.to_csv(rb.ROOT / f"reports_engine2/capacity_{'_'.join([period, *sw])}.csv")
pd.DataFrame({f"${a:,.0f}, {n}": b - pd.concat(cost[n, a]).groupby(level=0).sum() for n in ("linear", "NYSE large", "square root, central") for a in (1e6, 1e7)}).to_csv(rb.ROOT / f"reports_engine2/capacity_daily_{'_'.join([period, *sw])}.csv")  # for the figure in paper3/
