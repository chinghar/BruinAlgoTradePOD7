import sys; sys.path[:0] = ["src"]; import numpy as np, pandas as pd, time; from concurrent.futures import ThreadPoolExecutor; from netspec.edge import quake_eu as eu
U = pd.read_parquet(eu.RAW.parent / "quake_panels/eu_underlying.parquet"); names = ",".join(str(s) for s in sorted(U.s.unique()))
def one(y):
    f = eu.RAW / f"venues_{y}.parquet"
    if f.exists(): return y, 0
    d = eu.ask(f"select p.securityid::int s, p.exchange::int x, p.currency::int cur, p.date, p.closeprice::real px, p.totalreturn::real r, p.volume::float8 v from optionm_europe.security_price p join optionm_europe.security m using (securityid) where p.date between '{y}-01-01' and '{y}-12-31' and p.closeprice > 0 and m.issuetype = 1 and p.securityid in ({names})")
    d["date"] = pd.to_datetime(d.date); d.to_parquet(f, index=False, compression="zstd"); return y, len(d)
t = time.time()
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(one, range(2004, 2024)): print(*r, round(time.time() - t), flush=True)
