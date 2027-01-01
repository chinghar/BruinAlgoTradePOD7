"""Do index returns follow the day a large move leaves a rolling volatility window? CRSP value-weighted market, 1997-2012, and the ETFs on disk."""
import numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).parent; r, me = (pd.read_parquet(O / f"{n}.parquet") for n in ("r", "me"))
w = me.shift(1).where(r.notna()); m = (r * w).sum(axis=1) / w.sum(axis=1); m = m.iloc[1:]
e = pd.read_parquet("data/v2/raw/etf/dsf_1998_2012.parquet"); print(e.columns.tolist(), len(e)); 
def scan(x, k=3):
    v = x ** 2; out = {}
    for N in range(8, 300):
        V = v.rolling(N).mean(); F = (v.shift(N - 1) - v.rolling(10).mean()) / (N * V)          # known today: relative fall of the window variance at tomorrow's roll
        f = F.clip(-.5, .5); y = x.rolling(k).sum().shift(-k) / (v.rolling(60).mean() ** .5); d = pd.concat([f, y, V ** .5], axis=1).dropna(); d.columns = ["f", "y", "V"]
        b = np.linalg.lstsq(np.c_[np.ones(len(d)), (d.f - d.f.mean()) / d.f.std(), (d.V - d.V.mean()) / d.V.std()], d.y, rcond=None)[0]; out[N] = b[1]
    return pd.Series(out)
s = scan(m); z = (s - s.rolling(15, center=True).median()); print("market: mean", s.mean().round(3), "sd over windows", z.std().round(3)); print({n: (round(s[n], 3), round(z.get(n, np.nan) / z.std(), 1)) for n in (10, 20, 21, 22, 30, 40, 42, 60, 61, 63, 65, 90, 100, 120, 125, 126, 130, 180, 200, 250, 251, 252, 253, 260)}); print("top", (z / z.std()).sort_values().round(1).iloc[[0, 1, 2, -3, -2, -1]].to_dict())
