"""Book with slow arms added: arms between days over one week and one quarter join the damped daily arm. Wider universe, upper-bound version (today's arm without auctions)."""
import sys
from w7 import *
c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.); ms = np.nanmedian(np.where(ok, sd, np.nan), 1); ms = np.where(np.isfinite(ms), ms, .02); heat = np.clip(.02 / ms, .3, 2)[:, None]; Z1, Z3 = zc(V["D1"]), zc(V["D3"]); a_ = .5 ** .1; L = np.vstack([np.zeros((1, N)), a_ * decay(Z1, 10)[:-1]]) + Z3; Bs = {w: np.vstack([np.zeros((1, N)), between(w)[0][:-1]]) for w in (5, 60)}; z_ = lambda x, c: zc(np.where(np.isfinite(x), x, np.nan), c)
from netspec.edge import ratchet
def full(o): m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); return line(o) + f" Lo {ratchet.lo_sharpe(m):.2f}"
print("std: daily state", round(float(L[ok].std()), 4), "week", round(float(z_(Bs[5], .3)[ok].std()), 4), "quarter", round(float(z_(Bs[60], .6)[ok].std()), 4))
for lab, X in (("daily arms only", L), ("+ .3 week", L + .3 * z_(Bs[5], .3)), ("+ .3 quarter", L + .3 * z_(Bs[60], .6)), ("+ .3 week + .3 quarter", L + .3 * z_(Bs[5], .3) + .3 * z_(Bs[60], .6)), ("week and quarter only", .3 * z_(Bs[5], .3) + .3 * z_(Bs[60], .6))): print(f"{lab:26s}", full(trade(target(X, size=1 / rc) * heat)), flush=True)
