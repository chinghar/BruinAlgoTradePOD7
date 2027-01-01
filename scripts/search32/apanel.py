"""Day x stock panels (log total-return price, turnover, yen volume, open) for one market."""
import numpy as np, pandas as pd, sys
from pathlib import Path
R = Path("data/v2/raw/echo"); O = Path(__file__).parent / "asia"; O.mkdir(exist_ok=True)
def build(loc, y0, y1, tag):
    d = pd.concat([pd.read_parquet(R / f"{loc}_{y}.parquet", columns=["gvkey", "iid", "date", "o", "p", "aj", "tr", "v", "sho"]) for y in range(y0, y1 + 1)], ignore_index=True).drop_duplicates(["gvkey", "iid", "date"])
    d["dv"] = d.p * d.v.fillna(0); m = d.groupby(["gvkey", "iid"]).dv.sum().reset_index().sort_values("dv").drop_duplicates("gvkey", keep="last"); d = d.merge(m[["gvkey", "iid"]])
    t = d.assign(x=d.v > 0).groupby("date").x.mean(); d = d[d.date.isin(t[t > .5].index)]; d["lp"] = np.log(d.p / d.aj.fillna(1) * d.tr.fillna(1)); d["lo"] = np.log((d.o.where(d.o > 0)) / d.aj.fillna(1) * d.tr.fillna(1)); d["to"] = d.v / d.sho.where(d.sho > 0)
    for c in ("lp", "lo", "to", "dv", "p"): d.pivot(index="date", columns="gvkey", values=c).astype("float32").to_parquet(O / f"{tag}_{c}.parquet")
    s = d.pivot(index="date", columns="gvkey", values="sho"); ((s * d.pivot(index="date", columns="gvkey", values="p")).astype("float32")).to_parquet(O / f"{tag}_me.parquet"); return d.date.nunique(), d.gvkey.nunique()
if __name__ == "__main__": print(sys.argv[4], build(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
