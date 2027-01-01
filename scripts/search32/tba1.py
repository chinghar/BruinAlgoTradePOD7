"""Mortgage coupon chain 2011-2015: how far is a coupon from its neighbours, and does the gap close? Prices = interdealer medians, half-hour windows."""
import numpy as np, pandas as pd, glob
from pathlib import Path
O = Path(__file__).parent; d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(O / "tba/201[1-5]_*.parquet")))], ignore_index=True); d["d"] = pd.to_datetime(d.d); d["sd"] = pd.to_datetime(d.sd)
d["ag"] = d.c.str[:3]; d["term"] = d.c.str[6]; d["cp"] = d.c.str[3:5].astype(int) + d.c.str[5].map({"0": 0, "1": .25, "2": .5, "3": .75, "4": .125}).fillna(9); d["m"] = d.c.str[7]
y = d[(d.nc >= 4)]; y = y.assign(s=(y.pcb - y.pcs) * 32); print("customer buy minus customer sell, ticks:"); print(y.groupby(["ag", "term", "cp"]).s.agg(["median", "size"]).query("size>1000").round(2).T.to_string())
# settlement date of each contract: the most common one in its last month
sd = d[d.nd >= 3].groupby(["c", d.sd.dt.to_period("M")]).agg(s=("sd", lambda x: x.mode().iloc[0]), n=("nd", "sum")).reset_index(); print(sd.query("c.str.startswith('01F0406')").head(14).to_string())
d.to_parquet(O / "tba_dev.parquet"); print(d.groupby("w").nd.sum().to_dict())
