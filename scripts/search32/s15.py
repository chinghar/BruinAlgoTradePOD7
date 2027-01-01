"""Move and distance both on half-hour blocks; joint weights to day 1, 5, 10 and 20."""
from s11 import *
d30 = D_["|step| blocks of 30 min"]; q = d30 / mean(d30) - 1; lp30 = P_[1][4]; m30 = lp30[:, :, -1] - lp30[:, :, 0]; z30 = np.where(w_, np.clip(m30 / sdd, -6, 6), np.nan); own3 = np.nan_to_num(np.stack([resid(z30[i], t) for i, t in enumerate(days)])); com3 = np.where(w_, np.nan_to_num(z30), 0) - own3
for lab, o_, c_ in (("move to the last hour", own, com), ("move to the last half-hour", own3, com3)): print(lab); go({"own x q": o_ * q, "own": o_, "common x q": c_ * q, "arm": armn, "inside": insn}, hs=((1, 1), (1, 5), (1, 10), (1, 20)), u=V_)
