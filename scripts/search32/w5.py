"""Constant risk instead of constant gross: gross scaled by the market's typical daily sd. Upper-bound version (today's arm without auctions)."""
from wide import *
from netspec.edge import ratchet
Z1, Z3 = zc(V["D1"]), zc(V["D3"]); c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.); ms = np.nanmedian(np.where(ok, sd, np.nan), 1); ms = np.where(np.isfinite(ms), ms, .02)
def full(o): m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); return line(o) + f" Lo {ratchet.lo_sharpe(m):.2f} worst month {m.min() * 100:.1f}% ret {o.net.mean() * 252:.3f}"
for hl in (10, 15):
    a = .5 ** (1 / hl); W = target(np.vstack([np.zeros((1, N)), a * decay(Z1, hl)[:-1]]) + Z3, size=1 / rc)
    for lab, s in (("constant gross", np.ones(T)), ("gross ~ 1/sd", np.clip(.02 / ms, .3, 2)), ("gross ~ 1/sd^2", np.clip((.02 / ms) ** 2, .2, 2.5))): print(f"hl {hl} {lab:16s}", full(trade(W * s[:, None])), flush=True)
