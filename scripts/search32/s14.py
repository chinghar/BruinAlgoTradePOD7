"""Scale of the clock distance over the years, and raw against relative distance."""
from s11 import *
d30 = D_["|step| blocks of 30 min"]; md, m3 = mean(d60), mean(d30)
for y in range(2005, 2013): k = yr[days] == y; q = d60[k][w_[k]]; print(y, "mean D", q.mean().round(3), "sd", q.std().round(3), "median", np.median(q).round(3), end=" | ")
print()
def own_(Dq, lab):
    b = mean(Dq); X = {"own x D": own * (Dq - b), "own": own, "common x D": com * (Dq - b), "arm": armn, "inside": insn}; C = [up(np.where(U[days], y, 0)) for y in X.values()]; o_ = []
    for h in (1, 5, 10): w, s = nmulti(C, 1, h, V_, max(1, int(h * dens) + 2)); o_.append(f"d{h} own {w[0] * C[0][V_].std() * 100:.2f} (t {w[0] / s[0]:.1f}) common {w[2] * C[2][V_].std() * 100:.2f} (t {w[2] / s[2]:.1f})")
    print(f"{lab:22s}", " | ".join(o_), flush=True)
own_(d60, "raw, hours"); own_(d60 / md, "relative, hours"); own_(d30 / m3, "relative, half-hours"); own_(.5 * (d60 / md + d30 / m3), "relative, both"); own_(np.clip(d60 / md, 0, 3), "relative, cut at 3"); own_(np.log(np.maximum(d60, .01) / md), "log")
