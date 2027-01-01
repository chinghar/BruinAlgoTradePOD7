"""How late must the orders really be? Same book, same fills in the auction, but the limits are set from real quotes taken earlier than 15:59:50.
Usage: delay.py pull FIRSTYEAR LASTYEAR [WORKERS] | delay.py FIRSTYEAR LASTYEAR"""
import gc, sys, time, warnings
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
sys.path[:0] = ["src", "scripts/kick"]
from netspec.edge import bt, kick as k

RAW, AT = k.RAW, {"155900": 60, "155920": 40, "155930": 30, "155940": 20, "155945": 15}  # quote time and seconds before the close
clock = lambda s: f"{s[:2]}:{s[2:4]}:{s[4:]}"


def one(days):
    from podseven.data import connect, query
    for i in range(10):
        try:
            db = connect(); break
        except EOFError:
            time.sleep(15)
    db.connection.connection.cursor().execute("set columnar.qual_pushdown_correlation_threshold = 0"); case = " ".join(f"when time_m < '{clock(s)}' then '{s}'" for s in AT); bad = []
    for d in days:
        try:
            q = query(db, f"select sym_root sym, case {case} end at, (array_agg(best_bid order by time_m desc))[1]::real b, (array_agg(best_ask order by time_m desc))[1]::real a from taqm_{d[:4]}.complete_nbbo_{d} where time_m >= '15:57:00' and time_m < '{clock(list(AT)[-1])}' and sym_suffix is null and best_bid > 0 and best_ask > best_bid group by 1, 2")
            b, a = (q.pivot(index="sym", columns="at", values=v).reindex(columns=list(AT)).ffill(axis=1) for v in ("b", "a"))
            for s in AT:  # the last one written marks the day as done
                pd.DataFrame(dict(b=b[s], a=a[s])).dropna().astype("float32").reset_index().to_parquet(RAW / "earlier" / s / "anchor" / f"{d}.parquet")
        except Exception as e:
            db.connection.connection.rollback(); bad.append((d, type(e).__name__))
    db.close(); return bad


def main(first, y1):
    import run as r, run2 as v
    M, B, O = r.spy(2003, y1), None, {}
    for s in AT:  # the engine looks for the day files and the symbol files in one folder
        for f in RAW.glob("iid_*.parquet"):
            if not (RAW / "earlier" / s / f.name).exists():
                (RAW / "earlier" / s / f.name).symlink_to(f)
    for kind in ("stocks", "others"):
        F, D, ids = k.load(2004, y1, kind); P = k.panel(F, D, ids); B = B or k.fit(P, k.states(P, {**k.peers(P), **k.week(P)}), v.USE, range(first, y1 + 1)); be, h = k.betas(P, M), k.temperature(P)
        for s, sec in AT.items():
            k.RAW = RAW / "earlier" / s; F2, got = k.anchored(F, D, ids, kind); k.RAW = RAW; P2 = k.panel(F2, D, ids)
            O[s, kind] = k.backtest(P2, k.predict(P2, k.states(P2, {**k.peers(P2), **k.week(P2)}, P, k.NOISE * (sec / 10) ** .5), v.USE, B), M, f"{first}-01-01", f"{y1}-12-31", be, **r.BOOK, heat=h)[v.ADD]; del F2, P2; gc.collect()
        del F, P; gc.collect()
    for s, sec in AT.items():
        o = O[s, "stocks"].add(O[s, "others"].reindex(O[s, "stocks"].index), fill_value=0.0); m = o.net.groupby(o.index.to_period("M")).sum(); print(f"limits from the real quotes of {clock(s)}: net Sharpe {bt.sharpe(o.net, 252):.2f} daily, {bt.sharpe(m, 12):.2f} monthly, {o.net.mean() * 252:.2%} a year, earned {o.gross.sum() / o.to.sum() * 1e4:.1f} bp per dollar traded")


if __name__ == "__main__":
    if sys.argv[1] == "pull":
        for s in AT:
            (RAW / "earlier" / s / "anchor").mkdir(parents=True, exist_ok=True)
        D = sorted(f.stem for f in (RAW / "anchor").glob("20*.parquet") if int(sys.argv[2]) <= int(f.stem[:4]) <= int(sys.argv[3]) and not (RAW / "earlier" / list(AT)[-1] / "anchor" / f.name).exists()); n = 10; L = [D[i:i + n] for i in range(0, len(D), n)]; t0 = time.time(); print(len(D), "days", flush=True)
        with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 5) as ex:
            for i, bad in enumerate(ex.map(one, L)):
                print("blocks", i + 1, "of", len(L), bad, round(time.time() - t0), flush=True)
    else:
        main(int(sys.argv[1]), int(sys.argv[2]))
