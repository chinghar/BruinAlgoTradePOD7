"""Angular momentum: torque (relative volume times arm) accumulated with friction. Friction time, arms, peers, what is left after known states. 2005-2012."""
from tbase import *; from lab import neighbours
def decay(x, hl): a = .5 ** (1 / hl); o = np.zeros_like(x); z = np.nan_to_num(x); o[0] = z[0]; [o.__setitem__(t, a * o[t - 1] + z[t]) for t in range(1, len(x))]; return o
def book2(L_, lag=0, capital=1e7, gross=2.0, cap=.02, band=0.0, neut=None):
    """L_: state known at close t; weights L/sd, industry-neutral (and neutral to columns in neut), optional no-trade band as share of the position scale"""
    W = np.where(ok & np.isfinite(sd), L_ / sd, 0); act = ok & np.isfinite(sd)
    for _ in range(2):
        a = np.zeros_like(W)
        for g_ in range(ind.max() + 1): c_ = ind == g_; k_ = act[:, c_].sum(1, keepdims=True); a[:, c_] = np.where(act[:, c_], W[:, c_].sum(1, keepdims=True) / np.maximum(k_, 1), 0) * (k_ > 2)
        W = np.where(act, W - a, 0)
        if neut is not None:
            for t in range(T):
                j = np.flatnonzero(act[t]); 
                if len(j) > 100: F = neut[t, j]; W[t, j] -= F @ np.linalg.lstsq(F, W[t, j], rcond=None)[0]
        W = np.clip(W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-9) * gross, -cap, cap)
    if band > 0:
        H = np.zeros_like(W); sc = band * gross / np.maximum(act.sum(1), 1)
        for t in range(1, T): d_ = W[t] - H[t - 1]; H[t] = np.where(act[t], H[t - 1] + np.sign(d_) * np.maximum(np.abs(d_) - sc[t], 0), 0)
        W = H
    W = np.vstack([np.zeros((lag, N)), W[:-lag]]) if lag else W; tr = np.diff(W, axis=0, prepend=np.zeros((1, N))); usd = np.abs(tr) * capital; fee = (1e-4 + .0025 / np.where(px > 0, px, 30)) * np.abs(tr); im = np.where(np.isfinite(imp), imp, 1.7e-6) * np.sqrt(usd) * np.abs(tr); g0 = (W[:-1] * R[1:]).sum(1); cost = (fee + im).sum(1)[:-1] + np.maximum(-W, 0).sum(1)[:-1] * .005 / 252
    return pd.DataFrame({"gross": g0, "cost": cost, "net": g0 - cost, "to": np.abs(tr).sum(1)[:-1], "n": (W != 0).sum(1)[:-1]}, index=D[1:])["2005":]
CC = {k: np.clip(np.nan_to_num(dm(C[:, :, q].astype(float), ok)) / np.nanstd(C[:, :, q][ok]), -4, 4) * ok for q, k in enumerate(cn)}; r = np.clip(np.nan_to_num(rel, nan=1.0), 0, 10); dip, lh = CC["dipole: all trades - VWAP"], CC["light - heavy, mean of four"]; mix = (dip + lh) / 2; tq = mix * r
if __name__ == "__main__":
    for hl in (3, 5, 10, 15, 25, 40): rep(f"friction half-life {hl}", book2(decay(tq, hl)))
    for lab, v in (("dipole", dip), ("light-heavy", lh), ("count-mass buys", CC["count buys - mass buys"]), ("count-mass sells", CC["count sells - mass sells"]), ("retail-big buys", CC["retail - big, buys"]), ("retail-big sells", CC["retail - big, sells"])): rep(f"half-life 10, arm: {lab}", book2(decay(v * r, 10)))
    for b in (.25, .5, 1, 2): rep(f"half-life 10, no-trade band {b}", book2(decay(tq, 10), band=b))
    NB = neighbours(P); pk = np.zeros_like(tq)
    for a, b, c, n_ in NB: z = tq[a:b][:, c]; pk[a:b, c] = z[:, n_].mean(-1)
    np.save(O / "peertorque.npy", pk.astype("float32")); rep("half-life 10, peers' torque alone", book2(decay(pk, 10))); rep("half-life 10, own minus peers", book2(decay(tq - pk, 10))); rep("half-life 10, own plus 3 x peers", book2(decay(tq + 3 * pk, 10)))
