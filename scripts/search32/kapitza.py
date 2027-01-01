"""Kapitza test: a stock far above its peers stays up while it is shaken (heavy trading x volatility) and falls when the shaking stops. Largest 1700, 1997-2012."""
import numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).parent; L = lambda n: pd.read_parquet(O / f"{n}.parquet").astype("float32"); r, me, prc, to = L("r"), L("me"), L("prc"), L("to"); ok = (me.shift(1).rank(axis=1, ascending=False) <= 1500) & (prc.shift(1) >= 5) & r.notna()
e = r.sub(r.where(ok).mean(axis=1), axis=0).fillna(0); le = np.log1p(e.clip(-.9, 3)).cumsum(); run = le - le.shift(126); shake = (to * r.abs()).rolling(10).mean(); peak = (to * r.abs()).rolling(10).mean().rolling(60).max(); drop = np.log(shake / peak); level = np.log(shake / (to * r.abs()).rolling(250, min_periods=120).mean()); f = {h: (le.shift(-h) - le) * 1e4 for h in (5, 20, 60)}
D = r.index[260:-61:5]; out = []
def rows(x): return x.reindex(D).stack()
P = pd.DataFrame({"run": rows(run.where(ok)), "drop": rows(drop), "level": rows(level), **{f"f{h}": rows(x) for h, x in f.items()}}).replace([np.inf, -np.inf], np.nan).dropna(); g = P.groupby(level=0); P["qr"] = g.run.rank(pct=True); 
for lab, a in (("top 5% run-up", P[P.qr > .95]), ("top 20%", P[P.qr > .8]), ("bottom 20%", P[P.qr < .2]), ("bottom 5%", P[P.qr < .05])):
    for v in ("drop", "level"):
        b = (a.groupby(level=0)[v].rank(pct=True) * 5).clip(upper=4.999).astype(int); t = a.groupby([a.index.get_level_values(0), b])[["f5", "f20", "f60"]].mean().unstack(); s = []
        for h, k in ((5, 1), (20, 4), (60, 12)):
            m = t[f"f{h}"]; d = m[0] - m[4]; se = d.std() / (len(d) / k) ** .5; s.append(f"+{h}d: " + " ".join(f"{x:.0f}" for x in m.mean()) + f" | low-high {d.mean():.0f} (t {d.mean() / se:.1f})")
        print(f"{lab:14s} by {v:5s} (shaking: stopped ... strong)", " || ".join(s))
