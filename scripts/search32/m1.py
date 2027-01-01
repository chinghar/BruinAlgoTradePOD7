import sys, time; sys.path.insert(0, 'src'); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from netspec.edge import clocks as c, bt
y0, y1 = int(sys.argv[1]), int(sys.argv[2]); t = time.time(); Q = c.panel(y0, y1); print("panel", Q["ok"].shape, "taped", len(Q["taped"]), round(time.time() - t), flush=True)
u = Q["ok"] & np.isfinite(Q["dist"]); u[[i for i in range(len(u)) if i not in set(Q["taped"])]] = False
for k in ("arm", "gap", "move"): x = (Q[k] / Q["sd"])[u]; print(k, "tails .5/99.5", np.nanpercentile(x, [.5, 99.5]).round(3), "std", np.nanstd(x).round(4))
S = c.signal(Q); H = c.target(Q, c.fade(S)); o = c.trade(Q, H)[Q["days"][Q["taped"][15]]:Q["days"][Q["taped"][-1]]]; m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); print("net", round(bt.sharpe(o.net, 252), 2), "monthly", round(bt.sharpe(m, 12), 2), "gross", round(bt.sharpe(o.gross, 252), 2), "turn", o.turn.mean().round(2), "names", o.names.mean().round(), {y: round(bt.sharpe(x.net, 252), 2) for y, x in o.groupby(o.index.year)}, round(time.time() - t), "s")
