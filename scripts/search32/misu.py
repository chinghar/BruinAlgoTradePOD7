"""Unpaid purchases in Korea are force-sold at the open of day T+3: is the night before T+3 worse after heavy buying at T that then lost money? Same for other days and for Japan and Taiwan (no such rule)."""
import numpy as np, pandas as pd, sys
from pathlib import Path
O = Path(__file__).parent / "asia"; S_ = pd.Series
def run(k, N, y0, y1):
    L = lambda n: pd.read_parquet(O / f"{k}_{n}.parquet").astype("float32"); lp, lo, to, dv = L("lp"), L("lo"), L("to"), L("dv"); idx = lp.index; w = (idx >= y0) & (idx <= y1 + "-12-31")
    night, day = (lo - lp.shift(1)).clip(-.3, .3), (lp - lo).clip(-.3, .3); ok = (dv.rolling(60, min_periods=40).median().shift(1).rank(axis=1, ascending=False) <= N) & night.notna() & day.notna(); sd = lp.diff().rolling(60, min_periods=40).std().shift(1).clip(lower=.008)
    ab = (to / to.rolling(60, min_periods=40).median().shift(1)).clip(0, 10); cs = lambda x: x.where(ok).sub(x.where(ok).mean(axis=1), axis=0); out = []
    for name, y in (("night before the open", night), ("open to close", day)):
        Y = cs((y / sd).clip(-4, 4)).fillna(0).values; row = {}
        for tau in range(1, 11):
            loss = ((lp.shift(tau) - lp.shift(1)) / (sd * max(tau - 1, 1) ** .5)).clip(0, 3) if tau > 1 else ((lp.shift(1) * 0)); v = ab.shift(tau)
            x1 = cs(v - 1).fillna(0); x1 = x1.div(x1.where(ok).std(axis=1), axis=0).fillna(0).values; x2 = cs((v - 1).clip(lower=0) * loss).fillna(0); x2 = x2.div(x2.where(ok).std(axis=1), axis=0).fillna(0).values; x3 = cs(loss).fillna(0); x3 = x3.div(x3.where(ok).std(axis=1) + 1e-9, axis=0).fillna(0).values
            b = []
            for t in np.flatnonzero(w)[80:]:
                u = ok.values[t]; X = np.c_[x1[t, u], x2[t, u], x3[t, u]]; b.append(np.linalg.lstsq(X, Y[t, u], rcond=None)[0][1] if tau > 1 else np.nan)
            b = S_(b, dtype=float).replace([np.inf, -np.inf], np.nan).dropna(); row[tau] = f"{b.mean() * 1e4:.0f}({b.mean() / b.std() * len(b) ** .5:.1f})" if len(b) else "-"
        out.append(pd.Series(row, name=f"{k} {name}"))
    return pd.DataFrame(out)
print("slope (1e4 x own vol per sd of underwater excess volume, other terms held) by days since the purchase"); pd.set_option("display.width", 250)
for a in (("kr", 600, "2000", "2012"), ("jp", 1000, "2000", "2012"), ("tw", 500, "2000", "2012")): print(run(*a).to_string(), flush=True)
