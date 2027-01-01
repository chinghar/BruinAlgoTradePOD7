"""Version 2 sizes its SPY hedge from fills that are known only after the auction, and books it at SPY's closing price. This pulls SPY's own quotes of the minutes after the close and trades the hedge there instead.
Usage: hedge.py pull [WORKERS] | hedge.py FIRSTYEAR LASTYEAR DAILYFILE"""
import sys, time, warnings
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path[:0] = ["src"]
from netspec.edge import kick as k

OUT, AT = k.RAW / "spy_after", ("16:00:00", "16:00:10", "16:01:00", "16:05:00", "16:10:00")


def one(days):
    from podseven.data import connect, query
    for i in range(10):
        try:
            db = connect(); break
        except EOFError:
            time.sleep(15)
    db.connection.connection.cursor().execute("set columnar.qual_pushdown_correlation_threshold = 0"); case = " ".join(f"when time_m < '{t}' then '{t}'" for t in AT); rows, bad = [], []
    for d in days:
        try:
            q = query(db, f"select case {case} end at, (array_agg(best_bid order by time_m desc))[1]::real b, (array_agg(best_ask order by time_m desc))[1]::real a, count(*) n from taqm_{d[:4]}.complete_nbbo_{d} where sym_root = 'SPY' and sym_suffix is null and time_m >= '15:59:00' and time_m < '{AT[-1]}' and best_bid > 0 and best_ask > best_bid group by 1"); rows.append(q.assign(day=d))
        except Exception as e:
            db.connection.connection.rollback(); bad.append((d, type(e).__name__))
    db.close(); return pd.concat(rows) if rows else pd.DataFrame(), bad


if __name__ == "__main__" and sys.argv[1] == "pull":
    OUT.mkdir(exist_ok=True); D = sorted(f.stem for f in (k.RAW / "anchor").glob("20*.parquet") if f.stem >= "2013"); D = [d for d in D if not (OUT / f"{d[:6]}.parquet").exists()]; M = pd.Series(D).groupby([d[:6] for d in D]).apply(list); t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 5) as ex:
        for m, (q, bad) in zip(M.index, ex.map(one, M)):
            q.to_parquet(OUT / f"{m}.parquet"); print(m, len(q), bad, round(time.time() - t0), flush=True)
    sys.exit()

if __name__ == "__main__":
    a, b, daily = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; CAP, R = 5e7, "data/v2/raw/"; K = R + "kick/"; f = lambda y, o="": f"{K}crsp_{o}{y}.parquet" if o or y > 2024 else f"{R}crsp_{y}.parquet"
    S = pd.concat([pd.read_parquet(f(y, "others_"), columns=["permno", "date", "prc", "ret"], filters=[("permno", "==", 84398)]) for y in range(a - 2, b + 1)]).drop_duplicates("date").sort_values("date").set_index("date"); S.index = pd.to_datetime(S.index); s = S.ret.fillna(0.0)
    t = pd.read_parquet(f"{K}trades_{a}_{b}.parquet", columns=["day", "permno", "q", "h", "k"]); t["day"] = pd.to_datetime(t.day); ids = sorted(map(int, t.permno.unique())); N = []; mean = lambda x: x.rolling(250, min_periods=60).mean()
    for part in np.array_split(ids, max(1, len(ids) // 700)):  # in parts, to stay small in memory
        g = list(map(int, part)); c = pd.concat([pd.read_parquet(f(y, o), columns=["permno", "date", "ret"], filters=[("permno", "in", g)]) for y in range(a - 2, b + 1) for o in ("", "others_")]).drop_duplicates(["permno", "date"]); c["date"] = pd.to_datetime(c.date); r = c.pivot(index="date", columns="permno", values="ret").clip(-.15, .15); m = s.reindex(r.index).fillna(0.0)
        be = (mean(r.mul(m, axis=0)) - mean(r).mul(mean(m), axis=0)).div(mean(m ** 2) - mean(m) ** 2, axis=0).shift().clip(-4, 4).fillna(1.0); u = t[t.permno.isin(g)]; row, col = be.index.get_indexer(u.day), be.columns.get_indexer(u.permno); x = np.where((row >= 0) & (col >= 0), be.to_numpy()[row, col], 1.0); N.append(pd.Series(-u.q.to_numpy() * x).groupby(u.day.to_numpy()).sum())
    N = pd.concat(N, axis=1).sum(axis=1).sort_index(); i = s.index; nx = np.minimum(i.get_indexer(N.index) + 1, len(i) - 1); carried = (N * (1 + s.to_numpy()[nx])).shift().fillna(0.0); d = N - carried  # dollars of SPY bought at each close
    Q = pd.concat([pd.read_parquet(x) for x in sorted(OUT.glob("20*.parquet"))]); Q["day"] = pd.to_datetime(Q.day); B, A = (Q.pivot(index="day", columns="at", values=v).reindex(N.index) for v in ("b", "a")); px = S.prc.abs().reindex(N.index)
    e = pd.read_csv(daily, index_col=0, parse_dates=True)["both FULL"]; show = lambda n, x: print(f"{n}: net Sharpe {x.mean() / x.std() * 252 ** .5:.2f} daily, {(lambda m: m.mean() / m.std() * 12 ** .5)(x.groupby(x.index.to_period('M')).sum()):.2f} monthly, {x.mean() * 252:.2%} a year"); show("hedge at SPY's closing price, as tested", e)
    for at in AT:
        fill = A[at].where(d > 0, B[at]); off = (fill / px - 1).where(lambda x: x.abs() < .05); u = (d * off).fillna(0.0) / CAP; u.index = i[nx]; w = d.abs(); k_ = off.notna()
        show(f"hedge bought at SPY's ask and sold at its bid at {at} (quotes on {k_.mean():.1%} of days; price against us {1e4 * (d * off)[k_].sum() / w[k_].sum():.2f} bp per $ of SPY)", e - u.reindex(e.index).fillna(0.0))
        if at == "16:05:00":
            z = t.q - t.h; x = z.abs() * ((z.abs() > 1) & ~(t.k.notna() & (np.sign(z) == -np.sign(t.k)))); x = x.groupby(t.day).sum() * 25e-4 / CAP; x.index = i[np.minimum(i.get_indexer(x.index) + 1, len(i) - 1)]; show("  the same, and 25 bp more on every exit without a usable auction print", e - u.reindex(e.index).fillna(0.0) - x.reindex(e.index).fillna(0.0))
