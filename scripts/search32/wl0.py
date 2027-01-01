"""Pull daily prices of Asian exchanges with price limits, to 2012. One file a country and block of years."""
import sys, os; sys.path.insert(0, "src")
from podseven.data import connect
import pandas as pd
O = "data/v2/raw/echo/"; c = connect().connection.connection
for a in sys.argv[1:]:
    k, y0, y1 = a.split(":"); f = f"{O}{k}_lim_{y0}_{y1}.parquet"
    if os.path.exists(f): print("have", f); continue
    d = pd.read_sql(f"select gvkey, iid, datadate date, prccd p, prchd hi, prcld lo, ajexdi aj, trfd tr, cshtrd v, cshoc sho, exchg, prcstd, curcdd from comp_global_daily.g_secd where fic='{k}' and tpci='0' and datadate between '{y0}-01-01' and '{y1}-12-31' and prccd>0", c)
    for q in ("p", "hi", "lo", "aj", "tr", "v", "sho"): d[q] = pd.to_numeric(d[q], errors="coerce").astype("float64" if q in ("v", "sho") else "float32")
    d["date"] = pd.to_datetime(d.date); d.to_parquet(f); print(k, y0, y1, d.shape, d.gvkey.nunique(), "firms", d.curcdd.value_counts().head(2).to_dict(), d.exchg.value_counts().head(4).to_dict(), round(os.path.getsize(f) / 1e6), "MB", flush=True)
