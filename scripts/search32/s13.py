"""The joint two-clock law by year, neutral later returns."""
from s11 import *
base = {"own x D": own * d60, "own": own, "common x D": com * dd, "arm": armn, "inside": insn}; print("days", len(days))
go(base, hs=((1, 1), (1, 5), (1, 10)), u=V_, lab="all")
for y in range(2005, 2013):
    u = V_ & (yr == y)[:, None]; dens = u.any(1).sum() / max(np.ptp(np.flatnonzero(u.any(1))) + 1, 1); import s8; s8.dens = dens; go(base, hs=((1, 1), (1, 5)), u=u, lab=str(y))
