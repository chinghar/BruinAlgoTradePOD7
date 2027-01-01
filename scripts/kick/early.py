"""Plain limit orders can be hit between 15:59:50 and the auction. Cost of that against a fill at the auction price, on sampled days. Usage: early.py FIRSTYEAR LASTYEAR FOLDER (folder: one file a day with sym, lo, hi = lowest ask and highest bid of the last ten seconds)"""
import glob, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import run as r, run2 as v
from netspec.edge import kick as k

first, y1, fold = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; M = r.spy(2003, y1); B, U, tot = None, np.linspace(0, 3, 61), []
for kind in ("stocks", "others"):
    P, S, P2, S2 = v.feed(kind, y1, first, True); be, H = k.betas(P, M), k.temperature(P); B = B or k.fit(P, S, v.USE, range(first, y1 + 1)); f = k.predict(P2, S2, v.USE, B); D, ids = P["days"], P["ids"]; I = {n: i for i, n in enumerate(ids)}
    o, z = k.backtest(P2, f, M, f"{first}-01-01", f"{y1}-12-31", be, **r.BOOK, heat=H, detail=True); z["d"] = z.q - z.h; w = (S2["el"] + S2["pl"]) / P2["k"].clip(-.03, .03); A = P2["P"] / (1 + P2["k"]); tag = "" if kind == "stocks" else "others_"
    for p in sorted(glob.glob(fold + "/*.parquet")):
        day = pd.Timestamp(os.path.basename(p)[:8]); t = D.get_loc(day); s = pd.read_parquet(k.RAW / f"iid_{tag}{day.year}.parquet", columns=["date", "sym", "permno"]); e = pd.read_parquet(p).merge(s[s.date == day], on="sym").drop_duplicates("permno").set_index("permno")
        x = z[(z.day == day) & (z.d.abs() > 1) & z.k.notna()].set_index("permno").join(e[["lo", "hi"]], how="inner"); j = np.array([I[n] for n in x.index], int)
        if not len(j):
            continue
        b, kk, h = B[day.year], x.k.to_numpy(), x.h.to_numpy(); take = lambda Q: Q[t, j] if isinstance(Q, np.ndarray) else Q.to_numpy()[t, j]; sd, ww, px, adv, imp, auc, a = (take(Q) for Q in (P2["sd"], w, P2["P"], P2["adv"], P2["imp"], P2["auc"], A)); f0 = f[t, j]
        lim = np.fmin(.01 * adv, .1 * np.nan_to_num(auc, nan=np.inf)); cap = .03 * 5e7; lo, hi = np.maximum(h - lim, np.minimum(-cap, h)), np.minimum(h + lim, np.maximum(cap, h)); lo, hi = np.where(kk < 0, h, lo), np.where(kk > 0, h, hi)
        el = lambda c: np.clip(c, -k.YIELD * sd, k.YIELD * sd); g = lambda c: (b[0] * el(c) + b[1] * (c - el(c))) * ww  # the part of the forecast that moves with the auction price
        Q = np.array([np.abs(k.ladder(f0 - g(np.clip(kk, -.03, .03)) + g(np.clip(u * kk, -.03, .03)), h, 1e-4 + .0025 / px + .005 / 504, imp, r.BOOK["risk"] * H[t] * sd ** 2 / 5e7, lo, hi, r.BOOK["leave"]) - h) for u in U]); dq = np.diff(np.maximum.accumulate(Q, 0), axis=0); u = (U[1:] + U[:-1]) / 2
        lev = a * (1 + u[:, None] * kk); hit = np.where(kk < 0, x.lo.to_numpy() <= lev, x.hi.to_numpy() >= lev); loss = np.abs(kk) * (1 - u[:, None]) * dq * hit  # > 0: bought above (sold below) the auction price
        tot.append((kind, day.year, x.d.abs().sum(), loss[u < 1].sum(), -loss[u > 1].sum(), (dq * hit)[u < 1].sum(), (dq * hit)[u > 1].sum()))
    tot.append((kind, 0, o.to.sum(), o.net.sum(), 0, 0, 0)); del P, S, P2, S2
T = pd.DataFrame(tot, columns="kind year traded worse better early extra".split()); E = T[T.year == 0]; T = T[T.year > 0]
for n, x in [("all", T)] + list(T.groupby("kind")) + [(y, T[T.year.between(y, y + 3)]) for y in range(first, y1, 4)]:
    print(n, f"days {len(x)}, traded ${x.traded.sum() / 1e6:.0f}M, filled early {x.early.sum() / x.traded.sum():.1%} at a cost of {x.worse.sum() / x.traded.sum() * 1e4:.2f} bp per dollar traded, extra fills {x.extra.sum() / x.traded.sum():.1%} worth {x.better.sum() / x.traded.sum() * 1e4:.2f} bp")
print("net edge of the book on all days, bp per dollar traded", round(E.worse.sum() / E.traded.sum() * 1e4, 2))
