"""Attempts to break version 2 on its test years (new securities, repaired prices). Nothing here changes the rule or the verdict. Usage: attacks2.py"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import run2
from netspec.edge import bt, quake as q, quake_eu as eu, ratchet

COSTS = {"main": (.5, 5.), "full": (1., 5.), "doubled": (1., 10.)}
DROP = {"whole law": [], "without budget": ["budget"], "without shock memory": ["shock memory"], "without report terms": ["quake due", "none due"], "without fall": ["fall"], "without far": ["far"], "budget alone": ["shock memory", "quake due", "none due", "fall", "far"], "shock memory alone": ["budget", "quake due", "none due", "fall", "far"]}


def laws(Z, years, teacher):
    """Forecasts of the law with some of its forces left out, constants fitted again each year."""
    Y, y, Q = Z.fri.dt.year.to_numpy(), q.centred(Z.y.clip(-1, 2), Z["T"]).to_numpy(float), Z.assign(t=Z["T"]); o = {k: np.full(len(Z), np.nan) for k in DROP}
    for a in years:
        past, now = (Y < a) & (Y >= a - q.SPAN) & teacher, Y == a; X = q.forces(Q, q.budget(Z, past)[0])
        for k, out in DROP.items():
            A = X.drop(columns=out).to_numpy(); o[k][now] = A[now] @ np.linalg.solve(A[past].T @ A[past], A[past].T @ y[past])
    return o


def paid(Z):
    """Dividends over the life of each straddle, as a share of the stock price."""
    o = pd.Series(0., Z.index)
    for g, (D, names, M) in {1: eu.moves(2010, 2023), 2: q.moves_others(2010, 2024)}.items():
        z = Z[Z.g == g]; d = np.nan_to_num(np.abs(M["r"] - M["rx"])); d = np.vstack([np.zeros(d.shape[1]), np.cumsum(np.where(d > .0005, d, 0), 0)]); i, e, j = D.get_indexer(z.date), D.searchsorted(z.fri, side="right") - 1, np.searchsorted(names, z.permno); o[z.index] = d[e + 1, j] - d[i + 1, j]
    return o


def score(z, f, extra=0.):
    """Book on the rows of z with forecast f; extra: further cost as a share of premium."""
    r = {}
    for c, (half, bp) in COSTS.items():
        o = q.book_by_edge(z.assign(hs=z.hs + extra / half), pd.Series(f, z.index), z.tx, half, bp); x = o.net; r |= {c: round(bt.sharpe(x, 12), 2), f"{c} Lo": round(ratchet.lo_sharpe(x), 2), f"{c} ret %": round(x.mean() * 1200, 1)} | ({"names": round(o.n.mean())} if c == "main" else {})
    return r


if __name__ == "__main__":
    Z = run2.load("repaired"); years = range(2013, 2025); f, tx, _ = q.walk_from(Z, years, (Z.g == 0).to_numpy()); L = laws(Z, years, (Z.g == 0).to_numpy()); k = (Z.g > 0) & Z.fri.dt.year.isin(years); Z["f"], Z["tx"] = f, tx; z = Z[k].copy(); L = {n: v[k.to_numpy()] for n, v in L.items()}; del Z; z["div"] = paid(z); R = {}
    for n, v in L.items():
        R[n] = score(z, v)
    z = z.sort_values(["g", "permno", "fri", "t"]); same = (z[["g", "permno", "fri"]] == z[["g", "permno", "fri"]].shift()).all(axis=1); gap = z.date - z.date.shift(); late = z.f.shift().where(same & (gap.dt.days <= 5)); m = late.notna(); R["one more day of delay"] = score(z[m], late[m]); R["same rows, no delay"] = score(z[m], z.f[m])
    for n, m in {"open interest in both legs": z.oi > 0, "open interest of 100 in both legs": z.oi >= 100, "both legs traded that day": z.volume > 0, "half-spread up to 5%": z.hs <= .05, "no dividend during life": z["div"] == 0, "no dividend above 1%": z["div"] < .01, "premium of at least 1": z.mid >= 1, "no stock calmer than 8% a year": z.h21 > np.log(.08), "no shock in the past 21 days": z["last"] > 21, "shock in the past 21 days": z["last"] <= 21}.items():
        R[n] = score(z[m], z.f[m])
    R["commission of 1.30 a straddle"] = score(z, z.f, 1.3 / 100 / z.mid)
    o = q.book_by_edge(z, z.f, z.tx); w = o.attrs["w"].w; t = z.loc[w.index].assign(w=w); days = z.drop_duplicates("t").groupby("fri").t.nunique(); t["c"] = (t.w * t.y - t.w.abs() * (.5 * t.hs + 5e-4 * t.traded)) / q.FULL / t.fri.map(days); by = t.groupby(["g", "permno"]).c.sum().sort_values(ascending=False); print("net from the ten best names", by.head(10).sum().round(3), "of", by.sum().round(3), "names traded", len(by), "share with a gain", (by > 0).mean().round(3)); best = set(by.head(10).index); m = np.array([(g, p) not in best for g, p in zip(z.g, z.permno)]); R["without the ten best names"] = score(z[m], z.f[m]); x = o.net.sort_values(ascending=False); print("best three cycles", x.head(3).round(3).to_dict()); R["without the three best cycles"] = {"main": round(bt.sharpe(x.iloc[3:], 12), 2), "main ret %": round(x.iloc[3:].mean() * 1200, 1)}
    rng = np.random.default_rng(1); P = []
    for _ in range(10):
        r = pd.Series(rng.random(len(z)), z.index); s = z.f.to_numpy()[np.lexsort((r, z["T"]))]; P.append(score(z, pd.Series(s, z.index[np.lexsort((np.arange(len(z)), z["T"]))]).reindex(z.index))["main"])
    R["forecasts dealt at random within the day, ten deals"] = {"main": round(np.mean(P), 2), "best": max(P)}
    T = pd.DataFrame(R).T; print(T.to_string()); book = 1e7 / 2 / 20; t["contracts"] = book / q.FULL * t.w.abs() / t.mid / 100; print("with 10 million dollars at peak: contracts a name and day", t.contracts.quantile([.5, .9, .99]).round(1).to_dict(), "| share of open interest where there is any", (t.contracts / t.oi)[t.oi > 0].quantile([.5, .9]).round(4).to_dict(), "| share of premium in options without open interest", (t.w.abs()[t.oi <= 0].sum() / t.w.abs().sum()).round(3), "| with no trade that day", (t.w.abs()[t.volume <= 0].sum() / t.w.abs().sum()).round(3))
    print("long side, short side: gross % a year", {s: round(float((t.w * t.y)[u].groupby(t.fri[u]).sum().div(days).mean() / q.FULL * 1200), 1) for s, u in (("long", t.w > 0), ("short", t.w < 0))}, "| average straddle % a cycle", round(float(z.groupby(["fri", "t"]).y.mean().groupby("fri").mean().mean() * 100), 2)); json.dump(R, open(run2.OUT / "attacks2.json", "w"), indent=1, default=float)
