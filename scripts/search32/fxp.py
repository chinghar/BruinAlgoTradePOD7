"""Pull currencies (Federal Reserve noon rates) and CRSP fixed-term Treasury returns, to 2012 only."""
import sys; sys.path.insert(0, "src")
from podseven.data import connect
import pandas as pd, os
os.makedirs("data/v2/raw/macro", exist_ok=True); c = connect().connection.connection
f = pd.read_sql("select * from frb_all.fx_daily where date<='2012-12-31' order by date", c); f.to_parquet("data/v2/raw/macro/fx.parquet"); print(f.shape, list(f.columns)); print(f.notna().sum().to_dict())
t = pd.read_sql("select column_name from information_schema.columns where table_schema='crsp_a_treasuries' and table_name='tfz_dly_ft' order by ordinal_position", c).column_name.tolist(); print(t)
d = pd.read_sql("select * from crsp_a_treasuries.tfz_dly_ft where caldt<='2012-12-31'", c); d.to_parquet("data/v2/raw/macro/tsy.parquet"); print(d.shape, d.caldt.min(), d.kytreasnox.value_counts().to_dict())
