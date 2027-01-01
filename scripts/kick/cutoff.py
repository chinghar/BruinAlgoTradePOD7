"""What if orders must be in earlier than 15:59:50? Random news is added to the 16:00 quotes, ten seconds at a time (moves measured on real quotes, as in the screen). Usage: cutoff.py FIRSTYEAR LASTYEAR"""
import gc, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import run as r, run2 as v
from netspec.edge import bt, kick as k

first, y1 = int(sys.argv[1]), int(sys.argv[2]); M = r.spy(2003, y1); B, O = None, {}
for kind, steps in (("stocks", (1, 2, 3, 6)), ("others", (1, 2, 3, 6))):
    F, D, ids = k.load(2004, y1, kind); P = k.panel(F, D, ids); G = {**k.peers(P), **k.week(P)}; B = B or k.fit(P, k.states(P, G), v.USE, range(first, y1 + 1)); be, h, late = k.betas(P, M), k.temperature(P), 1.0
    for n in range(1, max(steps) + 1):
        late = late * (r.jitter(F, P, D, ids, 100 + n + (50 if kind == "others" else 0), kind)["cb"] / F["cb"])  # one more ten-second step back
        if n in steps:
            P2 = k.panel({**F, "cb": F["cb"] * late, "ca": F["ca"] * late}, D, ids); f = k.predict(P2, k.states(P2, {**k.peers(P2), **k.week(P2)}, P, k.NOISE * n ** .5), v.USE, B); O[kind, n] = k.backtest(P2, f, M, f"{first}-01-01", f"{y1}-12-31", be, **r.BOOK, heat=h); del P2, f; gc.collect()
    del F, P, G, late; gc.collect()
for a, b in ((1, 1), (2, 2), (3, 3), (6, 6), (1, 6)):
    x = O["stocks", a].net.add(O["others", b].net, fill_value=0.0); m = x.groupby(x.index.to_period("M")).sum(); print(f"stocks ordered {10 * a} s before the close, others {10 * b} s: net Sharpe {bt.sharpe(x, 252):.2f} daily, {bt.sharpe(m, 12):.2f} monthly, {x.mean() * 252:.1%} a year")
