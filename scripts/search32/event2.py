"""Heavy-volume days: forecast the next days' return from the trade cloud, trained on earlier years only."""
import sys; exec(open(__file__.replace("event2", "event")).read().split("ev = ok &")[0])
from sklearn.ensemble import HistGradientBoostingRegressor as HG
raw = {h: np.vstack([cum[h:], np.full((h, N), np.nan)]) - cum - np.vstack([np.nan_to_num(n)[1:], np.full((1, N), np.nan)]) for h in (1, 2, 5, 10)}; raw = {h: v - np.nanmean(np.where(ok, v, np.nan), 1, keepdims=True) for h, v in raw.items()}
mv = np.clip((n + dd - np.nanmean(np.where(ok, n + dd, np.nan), 1, keepdims=True)) / sd, -8, 8); KN = ["night", "morning", "afternoon", "last place", "range place", "flow", "charge tick"]; NEW = [k for k in nm if k not in KN + ["kick"]]
for thr in (1.5, 2.5, 4):
    ev = ok & (rel > thr) & np.isfinite(mv); t, j = np.nonzero(ev); y = yr[t]; Z = np.asarray(X)[t, j].astype(float); m = mv[t, j][:, None]; s = np.sign(m); w = np.log(rel[t, j])[:, None]
    fx = lambda ks: (lambda A: np.nan_to_num(np.c_[A, A * s, m, m * w, s, s * w]))(Z[:, [nm.index(k) for k in ks]]); G = {"known": fx(KN), "known+cloud": fx(KN + NEW), "cloud only": np.nan_to_num(np.c_[Z[:, [nm.index(k) for k in NEW]], Z[:, [nm.index(k) for k in NEW]] * s])}
    for h in (1, 5, 10):
        tgt = np.clip(raw[h][t, j] / sd[t, j], -8, 8); o = {}
        for lab, A in G.items():
            for kind in ("ridge",) + (("trees",) if lab != "cloud only" else ()):
                p = np.full(len(t), np.nan)
                for yy in range(2007, 2013):
                    tr = (y < yy) & np.isfinite(tgt) & (t < np.searchsorted(yr, yy) - h - 1); te = y == yy
                    if kind == "ridge": B = A[tr]; sc = B.std(0) + 1e-9; K = (B / sc).T @ (B / sc); K[np.diag_indices_from(K)] *= 1.1; p[te] = (A[te] / sc) @ np.linalg.solve(K, (B / sc).T @ tgt[tr])
                    else: p[te] = HG(max_depth=4, learning_rate=.03, max_iter=150, min_samples_leaf=300, l2_regularization=50).fit(A[tr], tgt[tr]).predict(A[te])
                f = np.isfinite(p) & np.isfinite(raw[h][t, j]); d = pd.DataFrame({"y": y[f], "t": t[f], "p": p[f] * sd[t, j][f], "r": raw[h][t, j][f] * 1e4}); d["q"] = d.groupby("y").p.transform(lambda x: pd.qcut(x, 10, labels=False)); hi, lo = d[d.q == 9].groupby("y").r.mean(), d[d.q == 0].groupby("y").r.mean(); o[lab + " " + kind] = [f"{d.p.corr(d.r) * 100:.1f}", f"{d[d.q == 9].r.mean() - d[d.q == 0].r.mean():.0f}"] + (hi - lo).round(0).astype(int).tolist()
        print(f"volume > {thr}x, horizon {h} days, events per year {len(t) // 9}"); print(pd.DataFrame(o, index=["corr x100", "top-bottom tenth bp"] + list(range(2007, 2013))).T.to_string(), flush=True)
