"""Upper bound: how much of the next day's neutral return do the tape blocks of today (to 15:40) hold in all? Boosted trees on every block feature, taught on 2005-2007, read on 2011 and 2012; against the two-clock signal and plain reversal."""
import time; t0 = time.time()
from cube import *
from neut import resid, ncs, beta_, nr
from sload import load
import lightgbm as lgb, gc
M = get(); days = np.flatnonzero(np.asarray(M["n"][:, :, 5]).any(1)); G, gd = load(["ins_c10", "arm_c10", "last_c10"]); days = np.array([t for t in days if t in set(gd) and 130 < t < T - 2]); print("days", len(days), round(time.time() - t0), flush=True)
SETS = {"train": [t for t in days if yr[t] <= 2007], "2008-10": [t for t in days if 2008 <= yr[t] <= 2010], "2011": [t for t in days if yr[t] == 2011], "2012": [t for t in days if yr[t] == 2012]}
NAMES = [f"r{b}" for b in range(1, 13)] + [f"x{b}" for b in range(13)] + [f"u{b}" for b in range(13)] + ["own", "com", "q1", "q2", "own_q1", "own_q2", "com_q1", "com_q2", "arm", "ins", "last", "sum_rx", "sum_rabsx", "gapmean", "night", "p1", "p5", "p21", "adv", "sd", "px", "beta", "ntr", "own_vol", "own_ntr", "com_vol", "inst"]
def feats(ts):
    """Rows of all features for the days ts."""
    X_, Y_, K_ = [], [], []
    for a in range(0, len(ts), 60):
        k = np.array(ts[a:a + 60]); r, x, n, v, lp, full = moves(M, k, 1); r2, x2, *_ = moves(M, k, 2); u = full & ok[k] & np.isfinite(sd[k]); s_ = sd[k]
        for i, t in enumerate(k):
            j = np.flatnonzero(u[i])
            if len(j) < 300: continue
            sj = s_[i, j]; rb = np.clip(r[i, j] / sj[:, None], -4, 4); g_ = ind[j]; c = np.maximum(np.bincount(g_, minlength=ind.max() + 1), 1); rb = rb - np.stack([np.bincount(g_, weights=q, minlength=ind.max() + 1) for q in rb.T], 1)[g_] / c[g_][:, None]
            m = np.clip((lp[i, j, -1] - lp[i, j, 0]) / sj, -6, 6); z = np.full(N, np.nan); z[j] = m; own = np.nan_to_num(resid(z, t)[j]); com = m - own; d1, d2 = np.abs(x[i, j]).mean(1), np.abs(x2[i, j]).mean(1); q1, q2 = d1 / d1.mean() - 1, d2 / d2.mean() - 1
            def nn(y, lim): z = np.full(N, np.nan); z[j] = np.clip(np.nan_to_num(y[j] / sj), -lim, lim); return np.nan_to_num(resid(z, t)[j])
            arm, ins, last = nn(G["arm_c10"][t], .15), nn(G["ins_c10"][t], .05), np.nan_to_num(np.clip(G["last_c10"][t][j] / sj, -1, 1)); uv = np.log(np.maximum(v[i, j] * px[t - 1, j][:, None] / adv[t, j][:, None] * 13, 1e-3)); tv = np.log(np.maximum(v[i, j].sum(1) * px[t - 1, j] / adv[t, j], 1e-3)); nt = np.log(n[i, j].sum(1)); night = np.clip((lp[i, j, 0] - np.log(px[t - 1, j])) / sj, -6, 6); nz = nt - nt.mean(); vz = tv - tv.mean()
            X_.append(np.column_stack([rb, x[i, j], uv, own, com, q1, q2, own * q1, own * q2, com * q1, com * q2, arm, ins, last, (r[i, j] / sj[:, None] * x[i, j, 1:]).sum(1), (rb * np.abs(x[i, j, 1:])).sum(1), np.cumsum(x[i, j], 1).mean(1), night, ncs[t - 1, j] - ncs[t - 2, j], ncs[t - 2, j] - ncs[t - 6, j], ncs[t - 6, j] - ncs[t - 22, j], np.log(adv[t, j]), np.log(sj), np.log(px[t - 1, j]), beta_[t, j], nt, own * vz, own * nz, com * vz, tv]).astype("float32")); Y_.append(np.nan_to_num(nr[t + 1, j]).astype("float32")); K_.append(np.column_stack([np.full(len(j), t), j]))
    return np.concatenate(X_), np.concatenate(Y_), np.concatenate(K_)
def ic(p, y, K):
    d = pd.DataFrame({"p": p, "y": y, "t": K[:, 0]}); g = d.groupby("t"); a = g.apply(lambda q: np.corrcoef(q.p, q.y)[0, 1]); return a.mean() * 100, a.mean() / a.std() * len(a) ** .5, a.mean() / a.std() * 252 ** .5
if __name__ == "__main__":
    Xt, yt, Kt = feats(SETS["train"]); print("train", Xt.shape, round(time.time() - t0), flush=True); ds = lgb.Dataset(Xt, np.clip(yt, -5, 5), feature_name=NAMES, free_raw_data=False); V = {k: feats(SETS[k]) for k in ("2008-10", "2011", "2012")}; print("rest", {k: v[0].shape for k, v in V.items()}, round(time.time() - t0), flush=True)
    i_ = {n: k for k, n in enumerate(NAMES)}; two = lambda X: .02 * X[:, i_["own_q1"]] - .02 * X[:, i_["own"]] + .045 * X[:, i_["com_q1"]] + .45 * X[:, i_["arm"]] + 1.5 * X[:, i_["ins"]]
    for k, (X, y, K) in {"train": (Xt, yt, Kt), **V}.items(): print(f"{k:8s} two clocks IC {ic(two(X), y, K)[0]:.2f}% t {ic(two(X), y, K)[1]:.1f}   reversal IC {ic(-X[:, i_['own']], y, K)[0]:.2f}% t {ic(-X[:, i_['own']], y, K)[1]:.1f}", flush=True)
    mu, sg = Xt.mean(0), Xt.std(0) + 1e-9; Z = (Xt - mu) / sg; A = Z.T @ Z / len(Z); b = Z.T @ np.clip(yt, -5, 5) / len(Z); w = np.linalg.solve(A + .01 * np.eye(len(A)), b); del Z; gc.collect()
    for k, (X, y, K) in V.items(): a = ic((X - mu) / sg @ w, y, K); print(f"{k:8s} ridge on all features IC {a[0]:.2f}% t {a[1]:.1f}", flush=True)
    P = dict(objective="l2", learning_rate=.03, num_leaves=31, min_data_in_leaf=4000, feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, lambda_l2=50, num_threads=6, verbose=-1, seed=1, max_bin=127); B_ = None
    for n_ in (100, 200, 400):
        B_ = lgb.train(P, ds, n_ if B_ is None else n_ - B_.current_iteration(), init_model=B_, keep_training_booster=True); print("trees", n_, " ".join(f"{k}: IC {ic(B_.predict(X), y, K)[0]:.2f}% t {ic(B_.predict(X), y, K)[1]:.1f};" for k, (X, y, K) in V.items()), round(time.time() - t0), flush=True)
    imp = pd.Series(B_.feature_importance("gain"), NAMES).sort_values(ascending=False); print((imp / imp.sum() * 100).round(1).head(25).to_dict()); B_.save_model(str(pathlib.Path(__file__).parent / "ub.lgb"))
    np.savez(pathlib.Path(__file__).parent / "ub_pred.npz", **{f"{k}_{c}": a for k, (X, y, K) in V.items() for c, a in (("p", B_.predict(X)), ("K", K), ("two", two(X)))})
