"""Dividend futures in the year they expire: distance to the final value month by month, daily noise, and what buying and holding earned. Design years (to 2012) only."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import d, O
p = pd.read_parquet(O + "cash_om.parquet"); pd.set_option("display.width", 220)
for i, nm in {712879: "ESTX50 dividends", 737830: "FTSE 100 dividends", 738425: "CAC 40 dividends", 737803: "SMI dividends"}.items():
    x = d[d.id == i].copy(); x["yr"] = x.expiration.dt.year - x.date.dt.year; y = x[x.yr == 0].sort_values("date"); u = p[p.id == i].drop_duplicates("date").set_index("date").c; print(f"\n{nm}: contracts {x.expiration.nunique()}, paid-so-far index available {len(u)} days", "exchanges", x.groupby("ex").vol.sum().to_dict())
    for e, g in y.groupby("expiration"):
        g = g.sort_values("vol").drop_duplicates("date", keep="last").sort_values("date").set_index("date"); last = g.px.iloc[-1]; m = g.px.groupby(g.index.month).last(); a = u.reindex(g.index).groupby(g.index.month).last(); r = np.log(g.px).diff(); print(f"  {e.date()} last price {last:.1f} on {g.index[-1].date()} | final/price-1 in % at month end", ((last / m - 1) * 100).round(1).to_dict(), "| paid so far", a.round(1).to_dict() if a.notna().any() else "none", "| median volume", int(g.vol.median()), "| daily sd % H1/H2", round(r[g.index.month <= 6].std() * 100, 2), round(r[g.index.month > 6].std() * 100, 2))
