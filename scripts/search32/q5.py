"""Hedging with a friction band: return, risk and cost; books on the trees' forecasts and on the additive law."""
from q1 import *
for c in ("", "10", "20", "30"): print("band", c or "0", "sd", Z["y" + c].std().round(3), "mean", Z["y" + c].mean().round(4), "median hedge cost", Z["sc" + c].median().round(4))
pr = np.load(H / "q1_pred.npy"); z = Z[L]
for c in ("", "10", "20", "30"):
    q = z.assign(y=z["y" + c], sc=z["sc" + c]); print("band", c or "0", " | ".join(f"{fr}/{hb} gross {sh(o.gross):.2f} net {sh(o.net):.2f}" for fr, hb in ((.5, 1), (1, 1), (1, 2)) for o in [book(q, .6 * pr, fr, hb)]))
for k in (1., 1.5): print("edge over cost", k, [round(sh(book(z.assign(y=z.y20, sc=z.sc20), .6 * pr, fr, hb, k=k).net), 2) for fr, hb in ((.5, 1), (1, 1), (1, 2))])
