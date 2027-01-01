"""Costed book on the tree predictions of 2012, targets to day 1, 3, 5 and 10; nested sets."""
import time; t0 = time.time()
from ub import *
from netspec.edge import clocks as c, bt
Z = np.load(pathlib.Path(__file__).parent / "ub_data.npz"); Xt, Kt = Z["Xt"], Z["Kt"]; X, K = Z["2012_X"], Z["2012_K"]; i_ = {n: k for k, n in enumerate(NAMES)}
def fut(K, h): t, j = K.T; return (ncs[np.minimum(t + h, T - 1), j] - ncs[t, j]).astype("float32")
Q = c.panel(2012, 2012, tape=False); pos = {d: k for k, d in enumerate(Q["days"])}; tt = np.array([pos[D[t]] for t in K[:, 0]]); jj = Q["ids"].get_indexer(ids[K[:, 1]]); g = jj >= 0; win = slice(D[K[:, 0].min() + 10], "2012-12-28"); sh = lambda x, n=252: round(bt.sharpe(x, n), 2)
day_ = ["own", "com", "night", "p1", "p5", "p21", "adv", "sd", "px", "beta"]; vol_ = ["ntr", "inst", "own_vol", "own_ntr", "com_vol"]; clk = ["q1", "q2", "own_q1", "own_q2", "com_q1", "com_q2"]; gap = ["arm", "ins", "last"]
P = dict(objective="l2", learning_rate=.03, num_leaves=31, min_data_in_leaf=4000, feature_fraction=.4, bagging_fraction=.5, bagging_freq=1, lambda_l2=50, num_threads=6, verbose=-1, seed=1, max_bin=127)
for lab, f in (("day+vol", day_ + vol_), ("day+vol+clock+gap", day_ + vol_ + clk + gap), ("all", NAMES)):
    col = [i_[n] for n in f]; ds = lgb.Dataset(Xt[:, col], free_raw_data=False, params=P); pr = {}
    for h in (1, 5, 10):
        y = np.clip(fut(Kt, h), -5 * h ** .5, 5 * h ** .5); ds.set_label(y); pr[h] = lgb.train(P, ds, 200).predict(X[:, col])
    for h, half in ((1, .01), (1, 1), (1, 3), (5, 1), (5, 3), (5, 5), (10, 3), (10, 5), (10, 10)):
        L = np.zeros(Q["ok"].shape); L[tt[g], jj[g]] = pr[h][g]; H = c.target(Q, c.fade(L, half)) * c.cool(Q); o = c.trade(Q, H)[win]; z = c.trade(Q, H, capital=1.)[win]; print(f"{lab:18s} taught to day {h:2d} half-life {half:4.1f}: net {sh(o.net)} gross {sh(o.gross)} no impact {sh(z.net)} turn {o.turn.mean():.2f} lev {np.abs(H).sum(1)[np.abs(H).sum(1) > 0].mean():.2f}", {q: sh(w.net) for q, w in o.groupby(o.index.quarter)}, flush=True)
print(round(time.time() - t0))
