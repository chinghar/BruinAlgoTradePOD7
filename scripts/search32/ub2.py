"""Which block features carry the upper bound? Trees on nested feature sets, taught on 2005-2007, read on later years."""
import time; t0 = time.time()
from ub import *
Xt, yt, Kt = feats(SETS["train"]); V = {k: feats(SETS[k]) for k in ("2008-10", "2011", "2012")}; i_ = {n: k for k, n in enumerate(NAMES)}
np.savez(pathlib.Path(__file__).parent / "ub_data.npz", Xt=Xt, yt=yt, Kt=Kt, **{f"{k}_{c}": a for k, v in V.items() for c, a in zip("XyK", v)}); print("saved", round(time.time() - t0), flush=True)
R_, X_, U_ = [f"r{b}" for b in range(1, 13)], [f"x{b}" for b in range(13)], [f"u{b}" for b in range(13)]; day_ = ["own", "com", "night", "p1", "p5", "p21", "adv", "sd", "px", "beta"]; vol_ = ["ntr", "inst", "own_vol", "own_ntr", "com_vol"]; clk = ["q1", "q2", "own_q1", "own_q2", "com_q1", "com_q2"]; gap = ["arm", "ins", "last"]
S_ = {"day": day_, "day+vol": day_ + vol_, "day+vol+clock": day_ + vol_ + clk, "day+vol+clock+gap": day_ + vol_ + clk + gap, "day+vol+moves by block": day_ + vol_ + R_, "day+vol+volume by block": day_ + vol_ + U_, "day+vol+steps by block": day_ + vol_ + X_, "all but clock and gap": [n for n in NAMES if n not in clk + gap + X_ + ["sum_rx", "sum_rabsx", "gapmean"]], "all": NAMES}
P = dict(objective="l2", learning_rate=.03, num_leaves=31, min_data_in_leaf=4000, feature_fraction=.4, bagging_fraction=.5, bagging_freq=1, lambda_l2=50, num_threads=6, verbose=-1, seed=1, max_bin=127)
for k, f in S_.items():
    c = [i_[n] for n in f]; B_ = lgb.train(P, lgb.Dataset(Xt[:, c], np.clip(yt, -5, 5)), 200); print(f"{k:26s} {len(c):2d} " + "  ".join(f"{q}: {a[0]:.2f}% (t {a[1]:.1f})" for q, (X, y, K) in V.items() for a in [ic(B_.predict(X[:, c]), y, K)]), round(time.time() - t0), flush=True)
