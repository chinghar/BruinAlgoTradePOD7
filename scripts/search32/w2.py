"""Torque book on the wider universe. State: damped sum of earlier days (closing print included) plus today's arm without auction prints."""
import sys
from wide import *
what = sys.argv[1]; Z1, Z3 = zc(V["D1"]), zc(V["D3"])
def mix(new, hl, old=Z1): a = .5 ** (1 / hl); return np.vstack([np.zeros((1, N)), a * decay(old, hl)[:-1]]) + new
c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.)
if what == "a":
    for hl in (5, 10, 20):
        W = target(mix(Z3, hl))
        for cap_, m in ((1e7, 1.), (3e7, 1.), (1e7, 2.)): print(f"hl {hl} ${cap_ / 1e6:.0f}M cost x{m:.0f}", line(trade(W, capital=cap_, mult=m)), flush=True)
if what == "b":
    for hl in (10, 20): W = target(mix(np.zeros((T, N)), hl)); print(f"hl {hl} without today's arm (a day late) $10M", line(trade(W)), flush=True); W = target(decay(Z1, hl)); print(f"hl {hl} closing print inside (peek) $10M", line(trade(W)), flush=True)
if what == "c":
    for p_ in (.5, 1.): W = target(mix(Z3, 10), size=rc ** -p_); print(f"hl 10 size ~ cost^-{p_} $10M", line(trade(W)), flush=True); print(f"hl 10 size ~ cost^-{p_} $10M cost x2", line(trade(W, mult=2.)), flush=True); print(f"hl 10 size ~ cost^-{p_} $30M", line(trade(W, capital=3e7)), flush=True)
    for b_ in (.5, 1.): W = target(mix(Z3, 10), size=rc ** -.5); print(f"hl 10 size ~ cost^-.5 band {b_} $10M", line(trade(W, band=b_)), flush=True)
