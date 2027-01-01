"""Daily high, low and open of optionable common stocks (CRSP), one parquet per quarter. Usage: hl.py y0 y1"""
import sys, time, pathlib, threading, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src"); import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from podseven.data import connect
OUT = pathlib.Path("data/v2/raw/range"); OUT.mkdir(exist_ok=True); ids = ",".join(str(int(p)) for p in pd.read_parquet("data/v2/raw/vol/link.parquet").permno.unique()); loc = threading.local()
def one(a):
    y, q = a; f = OUT / f"{y}q{q}.parquet"
    if f.exists(): return "have"
    for k in range(4):
        try:
            if not hasattr(loc, "c"): loc.c = connect().connection.connection
            d = pd.read_sql(f"select permno::int permno, date, askhi::real hi, bidlo::real lo, openprc::real op, prc::real prc, vol::real vol from crsp.dsf where date between '{y}-{3 * q - 2:02d}-01' and '{pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0):%Y-%m-%d}' and permno in ({ids})", loc.c); d["date"] = pd.to_datetime(d.date); d.to_parquet(f, index=False, compression="zstd"); return len(d)
        except Exception as e: err = str(e)[:100]; loc.__dict__.pop("c", None); time.sleep(5 * (k + 1))
    return err
t = time.time()
with ThreadPoolExecutor(5) as ex: R = list(ex.map(one, [(y, q) for y in range(int(sys.argv[1]), int(sys.argv[2]) + 1) for q in (1, 2, 3, 4)]))
print(R[:3], [r for r in R if isinstance(r, str) and r != "have"], round(time.time() - t))
