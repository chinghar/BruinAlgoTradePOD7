"""The response is earned in the day, not overnight: so read the whole day, trade at the next open. NYSE and Amex only (cheap opening auction) and all stocks. Daily files, 2005-2012."""
import sys
from dpan import *
import openbk
V = arms(); who = sys.argv[1]; U = ok & (ex != 3) if who == "nyse" else ok; openbk.ok = U
for k in ("D3", "D1"):
    a = np.where(U, np.clip(V[k] / sd, -1.5, 1.5), np.nan); q = z(a, U=U)
    for hl in (5, 10, 20, 40):
        W = target(decay(q, hl)); print(f"{who} {k} hl {hl:<3} next open $10M", line(trade(W, "open")), flush=True)
        if hl in (10, 20): print(f"{who} {k} hl {hl:<3} next open $3M ", line(trade(W, "open", capital=3e6)), flush=True); print(f"{who} {k} hl {hl:<3} same close $10M", line(trade(W, "close")), flush=True); print(f"{who} {k} hl {hl:<3} next close $10M", line(trade(W, "close", lag=1)), flush=True)
