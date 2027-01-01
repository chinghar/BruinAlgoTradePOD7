"""Two-clock book: all parts together and apart. Gap-free stretch, signal at 15:40, closing auction, all costs, $10M. Usage: s12.py start end"""
import sys
from s11 import *
a0, a1 = D.searchsorted(pd.Timestamp(sys.argv[1])), D.searchsorted(pd.Timestamp(sys.argv[2])); have = np.zeros(T, bool); have[days] = True; hf = np.zeros(T, bool); hf[gd] = True; print("days in window", have[a0:a1].sum(), hf[a0:a1].sum(), "of", a1 - a0, flush=True)
c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.); win = slice(D[a0 + 15], D[a1 - 1])
def full_(y): a = np.zeros((T, N)); a[days] = np.where(w_, y, 0); return a
import wide
def sub(L, **kw):
    """Target and trade only inside the window (rows outside are zero)."""
    L = L.copy(); L[:a0] = 0; L[a1:] = 0; return trade(tgt(L), **kw)[win]
def tgt(L, gross=2.0, cap_=.02):
    W = np.zeros((T, N)); act = ok & np.isfinite(sd); W[a0:a1] = np.where(act[a0:a1], L[a0:a1] / sd[a0:a1] / rc[a0:a1], 0)
    for _ in range(2):
        for t in range(a0, a1):
            j = np.flatnonzero(act[t]); w0 = W[t, j]; g_ = ind[j]; n_g = np.bincount(g_, minlength=ind.max() + 1); m_g = np.bincount(g_, weights=w0, minlength=ind.max() + 1) / np.maximum(n_g, 1); w0 = w0 - np.where(n_g > 2, m_g, 0)[g_]; F = E_[t, j].astype(float); W[t, j] = w0 - F @ np.linalg.lstsq(F, w0, rcond=None)[0]
        W = np.clip(W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-9) * gross, -cap_, cap_)
    return W
slip = .076 * own * d60 - .02 * own + .33 * com * dd; gap_ = .37 * armn + 1.6 * insn
if __name__ == "__main__":
    for k, y in {"slip (own, common)": slip, "gap (arm, inside)": gap_, "both": slip + gap_, "gap: arm only": .37 * armn, "gap: inside only": 1.6 * insn}.items():
        for hl in ((10, 20) if k == "both" else (10,)): Ly = decay(full_(y), hl); o = sub(Ly); print(f"{k:20s} hl {hl:2d}", line(o), " no impact", s_(sub(Ly, capital=1.).net), " doubled", s_(sub(Ly, mult=2.).net), " $30M", s_(sub(Ly, capital=3e7).net), flush=True)
