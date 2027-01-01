import sys; sys.path.insert(0, 'src'); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from netspec.edge import clocks as c, bt
Q = c.panel(int(sys.argv[1]), int(sys.argv[2])); S = c.signal(Q); win = slice(Q["days"][Q["taped"][15]], Q["days"][Q["taped"][-1]]); sh = lambda x, n=252: round(bt.sharpe(x, n), 2); mo = lambda x: sh(x.groupby(x.index + pd.offsets.MonthEnd(0)).sum(), 12)
ms = np.nanmedian(np.where(Q["ok"], Q["sd"], np.nan), axis=1); cool = np.clip(.02 / np.where(np.isfinite(ms), ms, .02), .3, 2)[:, None]
for half in (10, 15, 20):
    H = c.target(Q, c.fade(S, half))
    for band in (.5, 1., 2., 3.):
        o, o2 = c.trade(Q, H, band)[win], c.trade(Q, H, band, mult=2.)[win]; k = c.trade(Q, H * cool, band)[win]; print(f"half {half} band {band}: net {sh(o.net)} / {mo(o.net)} gross {sh(o.gross)} turn {o.turn.mean():.2f} doubled {sh(o2.net)} | risk held level {sh(k.net)} / {mo(k.net)}", flush=True)
