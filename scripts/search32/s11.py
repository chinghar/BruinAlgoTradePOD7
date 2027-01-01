"""The price gap between the clocks (arm) next to the clock distance, neutral later returns. Arm between hourly blocks, arm inside ten-minute blocks (from the feature files), pull to the mean price."""
from s10 import *
import sfeat; from sload import load
G, gd = load(["ins_c10", "arm_c10", "last_c10"]); ix = {t: i for i, t in enumerate(days)}
def dn(y): o = np.zeros((len(days), N)); k = [t for t in gd if t in ix]; o[[ix[t] for t in k]] = np.nan_to_num(np.clip(y[k] / sd[k], *np.nanpercentile((y[k] / sd[k])[w_[[ix[t] for t in k]]], [.5, 99.5]))); return np.where(w_, o, 0)
neu = lambda y: np.nan_to_num(np.stack([resid(np.where(w_[i], y[i], np.nan), t) for i, t in enumerate(days)])); armb, ins = dn(G["arm_c10"]), dn(G["ins_c10"]); armn, insn = neu(armb), neu(ins)
if __name__ == "__main__":
    print("days", len(days), "with features", len(gd)); H_ = ((1, 1), (2, 5), (6, 10), (1, 5), (1, 10), (1, 20)); base = {"own x D": own * d60, "own": own, "common x D": com * dd}
    go({"arm": armn, "inside": insn}, hs=H_, u=V_); go({**base, "arm": armn, "inside": insn}, hs=H_, u=V_); go({**base, "arm": armn, "inside": insn, "arm x D": armn * dd}, hs=((1, 1), (1, 5), (1, 10)), u=V_)
