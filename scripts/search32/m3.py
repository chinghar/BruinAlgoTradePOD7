import sys; sys.path.insert(0, 'src'); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from netspec.edge import clocks as c, bt
y = int(sys.argv[1]); Q = c.panel(y, int(sys.argv[2]) if len(sys.argv) > 2 else y); k = Q["taped"][np.array([Q["days"][t].year >= y for t in Q["taped"]])]; win = slice(Q["days"][k[10]], Q["days"][k[-1]]); sh = lambda x, n=252: round(bt.sharpe(x, n), 2)
for lab, w in (("full", c.W), ("distance parts", {**c.W, "arm": 0, "gap": 0}), ("arm and gap", {**c.W, "own": 0, "slip": 0, "lag": 0}), ("plain", c.PLAIN)):
    H = c.target(Q, c.fade(c.signal(Q, w))) * c.cool(Q); o = c.trade(Q, H)[win]; z = c.trade(Q, H, capital=1., mult=1.)[win]; print(f"{lab:15s} net {sh(o.net)} gross {sh(o.gross)} no impact {sh(z.net)} turn {o.turn.mean():.2f} vol {o.net.std() * 252 ** .5:.3f}", {q: sh(x.net) for q, x in o.groupby(o.index.to_period('Q' if len(sys.argv) < 3 else 'Y').astype(str))}, flush=True)
