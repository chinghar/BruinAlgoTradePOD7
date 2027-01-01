"""Pull the European short register (positions to 2017) and daily prices of the firms in it (to 2017). Nothing later is read."""
import sys, os; sys.path.insert(0, "src")
from podseven.data import connect
import pandas as pd
O = "data/v2/raw/eushort/"; os.makedirs(O, exist_ok=True); c = connect().connection.connection
e = pd.read_sql("select country, position_holder h, isin, net_short_position s, position_date d, reporting_date rd from wrdsapps_eushort.eushort where position_date<='2017-12-31'", c); e.to_parquet(O + "reg.parquet"); ids = sorted(e["isin"].dropna().unique()); print("register", e.shape, "holders", e.h.nunique(), "isins", len(ids), e.country.value_counts().to_dict())
m = pd.read_sql("select gvkey, iid, isin, exchg, tpci from comp_global_daily.g_security where isin in (%s)" % ",".join(f"'{i}'" for i in ids), c); m.to_parquet(O + "map.parquet"); print("matched isins", m["isin"].nunique(), "securities", len(m)); k = sorted(set(m.gvkey)); out = []
for a in range(0, len(k), 400): out.append(pd.read_sql(f"select gvkey, iid, datadate date, prccd p, ajexdi aj, trfd tr, cshtrd v, cshoc sho, exchg, curcdd, prcstd from comp_global_daily.g_secd where gvkey in ({','.join(repr(x) for x in k[a:a+400])}) and datadate between '2012-06-01' and '2017-12-31' and prccd>0", c))
p = pd.concat(out); p = p.merge(m[["gvkey", "iid", "isin"]].drop_duplicates(["gvkey", "iid"]), on=["gvkey", "iid"]); p["date"] = pd.to_datetime(p.date); [p.__setitem__(q, pd.to_numeric(p[q], errors="coerce").astype("float64")) for q in ("p", "aj", "tr", "v", "sho")]; p.to_parquet(O + "px.parquet"); print("prices", p.shape, p["isin"].nunique(), p.curcdd.value_counts().head(8).to_dict())
