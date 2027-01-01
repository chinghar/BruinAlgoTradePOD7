"""Option quotes near the money for every trading day of each monthly cycle (front expiry), one parquet per year. Usage: oq.py time | oq.py y0 y1 workers"""
import sys, time, pathlib, threading; sys.path.insert(0, "src"); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
from podseven.data import connect
OUT = pathlib.Path("data/v2/raw/quake"); OUT.mkdir(parents=True, exist_ok=True)
def fridays(y0, y1): return [pd.Timestamp(y, m, 1) + pd.Timedelta(days=(4 - pd.Timestamp(y, m, 1).weekday()) % 7 + 14) for y in range(y0, y1 + 1) for m in range(1, 13)]
def plan(y0, y1, days):
    """(day, friday) pairs: every trading day after one monthly expiry up to 8 trading days before the next."""
    F = fridays(y0 - 1, y1 + 1); o = []
    for a, b in zip(F[:-1], F[1:]): i, j = days.searchsorted(a, side="right"), days.searchsorted(b, side="right"); o += [(days[k], b) for k in range(i, max(i, j - 7)) if y0 <= days[k].year <= y1]
    return o
def sql(d, f): ex = ",".join(f"'{(f + pd.Timedelta(days=k)).date()}'" for k in (-1, 0, 1)); return f"""select secid::int secid, cp_flag cp, (strike_price / 1000)::real k, best_bid::real bid, best_offer::real ask, impl_volatility::real iv, delta::real dl, volume::int vol, open_interest::int oi from optionm.opprcd{d.year}
 where date = '{d.date()}' and exdate in ({ex}) and abs(delta) between 0.3 and 0.7 and best_bid > 0 and best_offer > best_bid and ss_flag = '0'"""
loc = threading.local()
def one(a):
    d, f = a; p = OUT / f"{d:%Y%m%d}.parquet"
    if p.exists(): return "have"
    for k in range(6):
        try:
            if not hasattr(loc, "c"): loc.c = connect().connection.connection
            q = pd.read_sql(sql(d, f), loc.c); q["fri"] = f; q.to_parquet(p, index=False, compression="zstd"); return len(q)
        except Exception as e: err = str(e)[:100]; loc.__dict__.pop("c", None); time.sleep(5 * (k + 1))
    return err
def tdays(y0, y1): return pd.DatetimeIndex(sorted(pd.concat([pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["date"]) for y in range(y0 - 1, y1 + 1)]).date.unique()))
if __name__ == "__main__":
    if sys.argv[1] == "time":
        D = tdays(1999, 2012)
        for d in ("2000-03-28", "2006-05-30", "2012-03-27"): t = time.time(); J = [p for p in plan(1999, 2012, D) if p[0] == pd.Timestamp(d)]; c = connect().connection.connection; t = time.time(); q = pd.read_sql(sql(*J[0]), c); print(d, J[0][1].date(), len(q), q.secid.nunique(), "s", round(time.time() - t, 1), flush=True)
        print(q.head(3).to_string()); print(len(plan(1998, 2012, tdays(1998, 2012))), "days in the design")
    else:
        y0, y1, w = map(int, sys.argv[1:4]); J = plan(y0, y1, tdays(y0, y1)); t = time.time()
        with ThreadPoolExecutor(w) as ex:
            for i, r in enumerate(ex.map(one, J)):
                if isinstance(r, str) and r != "have" or i % 100 == 0: print(i, len(J), J[i][0].date(), r, round(time.time() - t), flush=True)
        print("done", round(time.time() - t))
