"""Last check of the give-back tilt on all pulled days before dropping it: one-day tilt, by year."""
from dm2 import *
U, tilt, imb, lev, cnt = feats("f"); t_ = nz(tilt, U); print("days", len(days), "stock-days", int(U.sum())); sh("tilt to 16:00", t_, U)
for y in (2010, 2011, 2012): v = U & (yr == y)[:, None]; sh(f"tilt {y}", nz(tilt, v), v)
