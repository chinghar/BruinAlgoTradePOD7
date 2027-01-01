"""Design panel of monthly stock straddles 1998-2012: spreads, returns and costs by year and by spread group."""
import sys, pickle, pathlib; sys.path.insert(0, "src"); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from netspec.edge import volosc as v
S = v.panel(1997, 2012); pickle.dump(S, open(pathlib.Path(__file__).parent / "strad.pkl", "wb"))
d = pd.concat([pd.DataFrame({"t": s["entry"], "y": s["y"], "hs": s["hs"], "sc": s["sc"], "m": s["margin"], "x": s["x"]}) for s in S.values()]).reset_index(); d["yr"] = d.t.dt.year
print(d.groupby("yr").agg(n=("y", "size"), y=("y", "mean"), med=("y", "median"), sd=("y", "std"), hs=("hs", "median"), hs25=("hs", lambda q: q.quantile(.25)), hs10=("hs", lambda q: q.quantile(.1)), sc=("sc", "median")).round(3).to_string())
