"""E13 (I5): variance risk premium via CBOE PutWrite (PUT) and BuyWrite (BXM) indices, monthly, 1997-2017 only
(sealed: 1991-1996 equity slice and the most recent 25% of this series, 2018-01 onward). Indices are gross of option
trading costs; a haircut of 1.5%/yr (roughly the gap between the PUTW ETF and its index) is subtracted.
Alpha vs Mkt-RF (and FF5+Mom)."""
import numpy as np, pandas as pd
from netspec.edge import data, bt, stocks

F = stocks.factors_monthly()
res = []
for s in ["PUT", "BXM"]:
    x = pd.read_csv(data.seal.ROOT / "data" / "v2" / "ext" / f"{s}.csv")
    x.index = pd.to_datetime(x.iloc[:, 0], format="%m/%d/%Y")
    px = x.iloc[:, 1].astype(float)
    px = px[(px.index >= "1997-01-01") & (px.index < "2018-01-01")]  # explicit seal for this series
    m = px.resample("ME").last().pct_change().dropna()
    for hc in [0.0, 0.015]:
        ex = m - F["RF"].reindex(m.index) - hc / 12
        for facs in [["Mkt-RF"], ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]]:
            a, t, be = bt.alpha(ex, F.reindex(ex.index)[facs], 6)
            res.append(dict(index=s, haircut=hc, facs=len(facs), n=len(ex), sr=bt.sharpe(ex, 12), alpha_ann=a * 12, alpha_t=t, b_mkt=be["Mkt-RF"]))
df = pd.DataFrame(res)
print(df.round(3).to_string(index=False))
bt.log({"id": "E13", "family": "I5 variance risk premium", "desc": "CBOE PUT/BXM monthly 1997-2017 (2018+ sealed as most recent 25%), haircut 0/1.5%/yr, alpha vs Mkt and FF5+Mom NW6",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
