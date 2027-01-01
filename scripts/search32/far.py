"""Near-the-money quotes of the SECOND monthly expiry, every trading day of each cycle. Usage: far.py y0 y1"""
import sys, time, pathlib, threading; sys.path.insert(0, "src"); import pandas as pd, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
from netspec.edge import quake as q
from podseven.data import connect
OUT = pathlib.Path("data/v2/raw/quake_far"); OUT.mkdir(exist_ok=True); loc = threading.local()
def plan(y0, y1, days):
    F, o = q.fridays(y0 - 1, y1 + 1), []
    for a, b, c in zip(F[:-2], F[1:-1], F[2:]): i, j = days.searchsorted(a, side="right"), days.searchsorted(b, side="right"); o += [(days[k], c) for k in range(i, j) if y0 <= days[k].year <= y1]
    return o
def one(a):
    d, f = a; p = OUT / f"{d:%Y%m%d}.parquet"
    if p.exists(): return 0
    for k in range(6):
        try:
            if not hasattr(loc, "c"): loc.c = connect().connection.connection
            x = pd.read_sql(q.sql(d, f), loc.c); x["fri"] = f; x.to_parquet(p, index=False, compression="zstd"); return len(x)
        except Exception as e: err = f"{d.date()} {str(e)[:90]}"; loc.__dict__.pop("c", None); time.sleep(5 * (k + 1))
    print("FAILED", err, flush=True); return 0
if __name__ == "__main__":
    y0, y1 = map(int, sys.argv[1:3]); J = plan(y0, y1, pd.DatetimeIndex(sorted(q.crsp(y0, y1, ["date"]).date.unique()))); t = time.time()
    with ThreadPoolExecutor(5) as ex: n = sum(ex.map(one, J))
    print("days", len(J), "rows", n, "sec", round(time.time() - t))
