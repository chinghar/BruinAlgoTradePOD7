"""Law A (energy budget and forces) against law B (every force and the implied level enter linearly); walk-forward 2003-2012."""
from q10 import *
six = ["b", "aftershock", "quake due", "none due", "fall", "far"]
def lawB(cols, span=8, clip=None):
    X = pd.DataFrame({"h5": Z.h5, "h21": Z.h21, "h63": Z.h63, "h252": Z.h252, "p21": Z.p_h21, "p63": Z.p_h63, "aftershock": Z.af10.clip(0, 1.5), "quake due": Z.exp, "none due": (Z.nx > 60) * 1., "fall": -Z.ad.clip(-.4, 0), "far": Z.ad12.abs().clip(0, 1), "iv": Z.iv, "iv_hot": (Z.iv - Z.h252).clip(-.25, .8)})[cols].astype("float64"); X = (X - X.groupby(Z.t).transform("mean")).to_numpy(); out = np.full(len(Z), np.nan); yd = Z.yd.to_numpy()
    for y in range(2003, 2013): k, v = (ty < y) & (ty >= y - span), ty == y; A = X[k]; out[v] = X[v] @ np.linalg.solve(A.T @ A, A.T @ yd[k])
    return out
A_ = law(six); v = np.isfinite(A_); print("IC A %.3f t %.1f" % ic(A_[v], Z[v])); oA = rows2("A: budget, six", A_)
A5 = law(six, hc=["h5"] + HC); rows2("A with 5-day heat", A5)
al = ["h5", "h21", "h63", "h252", "p21", "p63", "aftershock", "quake due", "none due", "fall", "far", "iv"]; B_ = lawB(al); print("IC B %.3f t %.1f" % ic(B_[v], Z[v])); rows2("B: linear forces + iv", B_); rows2("B, no peers", lawB([c for c in al if c not in ("p21", "p63")])); rows2("B, gap to long heat", lawB(al[:-1] + ["iv_hot"])); rows2("B without iv at all", lawB(al[:-1]))
print("top of the budget: mean demeaned return by b bin"); b = bud(2013, 15, HC); g = pd.cut(b - 0, [-3, -.8, -.5, -.3, -.15, 0, .1, .2, .3, .4, .6, 1, 3]); print(pd.DataFrame({"98-05": Z.yd[E].groupby(g[E]).mean(), "06-12": Z.yd[L].groupby(g[L]).mean(), "n": Z.yd.groupby(g).size()}).round(3).T.to_string())
np.savez(H / "q11.npz", A=A_, B=B_)
