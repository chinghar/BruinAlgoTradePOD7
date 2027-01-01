"""European futures (OptionMetrics Europe): closes of index, bond and rate futures, design years only (to 2012-12-31)."""
import sys; sys.path.insert(0, "src")
from podseven.data import connect
import pandas as pd, pathlib
O = pathlib.Path("data/v2/raw/futures_eu"); O.mkdir(exist_ok=True); c = connect().connection.connection; g = lambda s: pd.read_sql(s, c)
ids = g("select securityid, issuetype from optionm_europe.security where issuetype in (8, 34, 36)"); nm = g("select securityid, max(issuer) issuer from optionm_europe.security_name group by 1"); ids = ids.merge(nm, on="securityid"); ids.to_parquet(O / "names.parquet")
k = ",".join(str(int(x)) for x in ids.securityid)
d = g(f"select p.securityid::int id, p.futureid::int fut, p.exchange::int ex, p.closeprice::float8 px, p.volume::float8 vol, p.date, f.expiration from optionm_europe.futures_price p join optionm_europe.futures f on f.futureid=p.futureid and f.securityid=p.securityid and f.exchange=p.exchange where p.securityid in ({k}) and p.date <= '2012-12-31' and p.closeprice > 0")
d["date"], d["expiration"] = pd.to_datetime(d.date), pd.to_datetime(d.expiration); d.to_parquet(O / "design.parquet"); print(len(d), d.id.nunique(), d.date.min(), d.date.max())
v = d.groupby("id").agg(a=("date", "min"), b=("date", "max"), days=("date", "nunique"), vol=("vol", "sum")); v["vol"] /= v.days; v = v.join(ids.set_index("securityid").issuer); print(v[v.vol > 200].sort_values("vol", ascending=False).to_string())
