"""Static friction by stock: wider no-trade band where trading costs more, and smaller positions there. Earlier days D1, today D3."""
import sys
from dpan import *
import openbk
V = arms(); Q = {k: z(np.clip(V[k] / sd, -1.5, 1.5), U=ok) for k in ("D1", "D3")}; typ = 1e7 * 2 / np.maximum(ok.sum(1), 1)[:, None] * .3; c_ = 1e-4 + .0025 / pxx + openbk.ic_ * np.sqrt(typ); c_ = np.where(ok, c_, np.nan); rc = c_ / np.nanmedian(c_, 1, keepdims=True); rc = np.where(np.isfinite(rc), rc, 1)
print("cost one way, bp: 10/50/90%", np.round(np.nanpercentile(c_ * 1e4, [10, 50, 90]), 1))
hl = float(sys.argv[1]); a = .5 ** (1 / hl); L = np.vstack([np.zeros((1, N)), a * decay(Q["D1"], hl)[:-1]]) + Q["D3"]; W0 = target(L)
for lab, W, kw in (("base", W0, {}), ("band 0", W0, dict(band=0.)), ("band .5", W0, dict(band=.5)), ("band ~ cost^(1/3)", W0, dict(bmult=rc ** (1 / 3))), ("band ~ cost", W0, dict(bmult=rc)), ("band .5 ~ cost", W0, dict(bmult=rc, band=.5)), ("size ~ cost^-.5", target(L * rc ** -.5), {}), ("size ~ cost^-.5, band ~ cost", target(L * rc ** -.5), dict(bmult=rc)), ("size ~ cost^-1, band ~ cost", target(L / rc), dict(bmult=rc))): print(f"hl {hl:.0f} {lab:30s}", line(trade(W, "close", **kw)), flush=True)
