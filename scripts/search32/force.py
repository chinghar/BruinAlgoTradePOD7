"""The force law of traded volume: what does a dollar traded at distance x from today's price do to the next night and day? By trader type and age. Measured on 2004-2012."""
import numpy as np, pandas as pd, sys, time, gc
from pathlib import Path
from netspec.edge import engine as g
M = Path("data/v2/raw/micro"); O = Path(__file__).parent / "mp"; t0 = time.time()
P = g.load(2004, 2012); D, ids = P["days"], P["ids"]; X0, S_ = g.states(P); ok = P["ok"].to_numpy() & np.isfinite(S_["night"].to_numpy()) & np.isfinite(S_["day"].to_numpy()); T, N = ok.shape
Z = np.load(O / "X.npy", mmap_mode="r"); nm = pd.read_csv(O / "names.csv", header=None)[0].tolist(); K0 = ["night", "morning", "afternoon", "last place", "range place", "flow"]; base = np.concatenate([X0[:, :, :8], np.asarray(Z[:, :, [nm.index(k) for k in K0]])], -1); FL = np.asarray(Z[:, :, [nm.index(k) for k in ("charge retail", "charge 20k", "charge 50k", "charge count", "charge tick")]])
SP = ["retail buys", "retail sells", "big buys", "big sells", "other buys", "other sells"]; mass = np.zeros((6, T, N), "float32"); rel = np.full((6, T, N), np.nan, "float32"); adv = np.full((T, N), np.nan)
for y in range(2004, 2013):
    d = pd.read_parquet(M / f"{y}.parquet", columns=["date", "permno", "mid_4pm", "total_dollar_m", "buy_dv_lr", "sell_dv_lr", "buynumtrades_lr", "sellnumtrades_lr", "buy_dv_retail", "sell_dv_retail", "buy_dv_inst50k", "sell_dv_inst50k", "avg_buy_price_retail", "avg_sell_price_retail", "avg_buy_price_inst50k", "avg_sell_price_inst50k", "vwavg_buy_price_lr", "vwavg_sell_price_lr"]); o = [x for x in d if d[x].dtype == object]; d[o] = d[o].astype("float32")
    i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k].reset_index(drop=True), i[k], j[k]; adv[i, j] = d.total_dollar_m
    for s, (a, b) in enumerate((("buy", "buy"), ("sell", "sell"))):
        r, B, A = d[f"{a}_dv_retail"].fillna(0).astype(float), d[f"{a}_dv_inst50k"].fillna(0).astype(float), d[f"{a}_dv_lr"].fillna(0).astype(float); pr, pb, pa = d[f"avg_{a}_price_retail"].astype(float), d[f"avg_{a}_price_inst50k"].astype(float), d[f"vwavg_{a}_price_lr"].astype(float); rest = (A - r - B).clip(lower=0); sh = A / pa - (r / pr).fillna(0) - (B / pb).fillna(0); po = (rest / sh.where(sh > 0)).where(lambda q: (q / pa - 1).abs() < .03, pa)
        for q, (m_, p_) in enumerate(((r, pr), (B, pb), (rest, po))): mass[2 * q + s, i, j] = m_; rel[2 * q + s, i, j] = np.log(p_ / d.mid_4pm).clip(-.15, .15)
av = pd.DataFrame(adv).rolling(20, min_periods=10).median().shift().to_numpy(); mass = np.nan_to_num(mass / av[None]).clip(0, 5); rel = np.where(mass > 0, rel, np.nan)
ret = ((1 + P["night"]) * (1 + P["day"]) - 1).clip(-.5, .5); C = np.log1p(ret.fillna(0)).cumsum().to_numpy(); sd = ret.rolling(60, min_periods=40).std().shift().clip(lower=.005).to_numpy()
G0 = np.array([-2, -1.2, -.8, -.5, -.3, -.15, 0, .15, .3, .5, .8, 1.2, 2.]); G1 = np.array([-8, -5, -3.5, -2.5, -1.7, -1, -.5, 0, .5, 1, 1.7, 2.5, 3.5, 5, 8.]); AGES = {"today": ([0], G0), "1-4 days ago": (range(1, 5), G1), "5-20 days ago": (range(5, 21), G1)}
def hats(x, gr):
    x = np.clip(x, gr[0], gr[-1]); k = np.clip(np.searchsorted(gr, x, "right") - 1, 0, len(gr) - 2); w = (x - gr[k]) / (gr[k + 1] - gr[k]); return k, w
def feats(days):
    r, c = np.nonzero(ok[days]); r = days[r]; cols = []
    for lab, (ages, gr) in AGES.items():
        for s in range(6):
            H = np.zeros((len(r), len(gr)), "float32")
            for a in ages:
                q = r - a; v = q >= 0; x = (C[r, c] - C[np.maximum(q, 0), c] - rel[s, np.maximum(q, 0), c]) / sd[r, c]; m = np.where(v & np.isfinite(x), mass[s, np.maximum(q, 0), c], 0); k, w = hats(np.nan_to_num(x), gr); n = np.arange(len(r)); H[n, k] += m * (1 - w); H[n, k + 1] += m * w
            cols.append(H)
    F = np.concatenate(cols, 1); st = np.r_[0, np.flatnonzero(np.diff(r)) + 1]; cnt = np.diff(np.r_[st, len(r)]); F -= np.repeat(np.add.reduceat(F, st, 0) / cnt[:, None], cnt, 0); return r, c, F
Y = {k: (P[k].sub(P[k].where(P["ok"]).mean(axis=1), axis=0).shift(-1) / S_[k]).clip(-5, 5).to_numpy() for k in ("night", "day")}
qd = (D.year * 4 + D.quarter - 1).to_numpy(); nb, nf = base.shape[2] + FL.shape[2], sum(6 * len(gr) for _, gr in AGES.values()); p = nb + nf; A = {k: np.zeros((p, p)) for k in Y}; b = {k: np.zeros(p) for k in Y}; scale = None
blk = {"known": np.r_[:14], "known+flows": np.r_[:19], "force only": np.r_[19:p], "known+force": np.r_[:14, 19:p], "known+flows+force": np.r_[:p]}; rec = []; carry = None
for j in range(qd[0] + 1, qd[-1] + 1):
    dq = np.flatnonzero(qd == j)
    if ok[dq].sum() < 5000: continue
    r, c, F = feats(dq); V = np.concatenate([base[r, c], FL[r, c], F], 1).astype("float64")
    for k in Y:
        y = Y[k][r, c]; m = np.isfinite(y)
        if j >= 2006 * 4:
            for lab, ix in blk.items():
                Q = A[k][np.ix_(ix, ix)]; dg = np.sqrt(np.diag(Q)); big = dg > 1e-3 * np.median(dg); u_ = np.where(big, dg, 1.0); Q = Q / np.outer(u_, u_) * np.outer(big, big); B = np.linalg.solve(Q + np.diag(np.where(ix < nb, .01, .05)), b[k][ix] / u_ * big) / u_ * big; f = V[:, ix] @ B
                for t in np.unique(r): u = (r == t) & m; rec.append((D[t], k, lab, pd.Series(f[u]).rank().corr(pd.Series(y[u]).rank())))
                if j == qd[-1] and lab == "known+flows+force": np.save(O / f"kernel_{k}.npy", B)
        last = r < dq[-1]; u = m & last; A[k] = A[k] * .5 ** .25 + V[u].T @ V[u]; b[k] = b[k] * .5 ** .25 + V[u].T @ y[u]
    if j % 4 == 3: print(j // 4, round(time.time() - t0), end=" ", flush=True)
R = pd.DataFrame(rec, columns=["d", "k", "set", "ic"]); print("\nIC x100 by year, forecasts made only from earlier quarters"); print((R.groupby(["k", "set", R.d.dt.year]).ic.mean() * 100).unstack().round(2).to_string()); w = R.pivot_table(index="d", columns=["k", "set"], values="ic")
for k in Y: z = w[k]["known+flows+force"] - w[k]["known+flows"]; print(k, "gain of the force law over known+flows: IC x100", round(z.mean() * 100, 2), "t", round(z.mean() / z.std() * len(z) ** .5, 1))
pd.set_option("display.width", 220)
for k in Y:
    B = np.load(O / f"kernel_{k}.npy")[nb:]; o = 0
    for lab, (ages, gr) in AGES.items(): print(f"\n{k}: force of one average day's volume, in sd x1000, by distance (price now minus trade price, in daily sd); {lab}"); print(pd.DataFrame(B[o:o + 6 * len(gr)].reshape(6, -1) * 1e3, SP, gr).round(0).astype(int).to_string()); o += 6 * len(gr)
