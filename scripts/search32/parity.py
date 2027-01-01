"""Put-call parity of the chosen European straddles: (call - put) against (stock - strike), one day in five."""
import sys; sys.path[:0]=["src","scripts/quake"]; import numpy as np, pandas as pd, run2; from netspec.edge import quake_eu as eu
E = pd.read_parquet(run2.KEEP/"far_eu_test.parquet"); o = []
for t, g in list(E.groupby("t"))[::5]:
    x = pd.read_parquet(eu.RAW/f"{t}.parquet"); x = x[(x.fri == g.fri.iloc[0]) & x.s.isin(g.permno)]; m = x[x.cp=="C"].merge(x[x.cp=="P"], on=["s","x","k"], suffixes=("","p")); m["mid"] = (m.bid+m.ask+m.bidp+m.askp)/2; m = m.merge(g[["permno","mid","iv"]].assign(s=g.permno), on="s", suffixes=("","_z")); m = m[(m.mid/m.mid_z-1).abs()<1e-4].drop_duplicates("s"); o.append(pd.DataFrame({"s": m.s, "t": t, "gap": ((m.bid+m.ask-m.bidp-m.askp)/2-(m.u-m.k))/m.u}))
o = pd.concat(o); print("straddles", len(o), "parity gap, share of stock price: quantiles", o.gap.quantile([.01,.05,.25,.5,.75,.95,.99]).round(4).to_dict(), "| beyond 5%:", round(float((o.gap.abs()>.05).mean()),4)); o.to_parquet("data/v2/raw/quake_panels/parity.parquet")
