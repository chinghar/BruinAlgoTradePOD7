"""Stability reading: a bottom-heavy stock should spring back from the overnight gap, a top-heavy one should topple further. 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
S = Path(__file__).parent; d = pd.read_parquet(S / "dip.parquet"); d["gap"] = d.y_night.sub(d.y_night.groupby(d.date).transform("mean")).clip(-.1, .1); d["sdp"] = d.sort_values(["permno", "t"]).groupby("permno").day.transform(lambda x: x.rolling(60, min_periods=20).std().shift(1)).clip(lower=.005); d["gz"] = (d.gap / d.sdp).clip(-3, 3); d["dz"] = (d.day.sub(d.day.groupby(d.date).transform("mean")) / d.sdp).clip(-3, 3)
q = d.D.groupby(d.date).rank(pct=True); d["q"] = (q * 5).clip(upper=4.999)
d["rD"] = q - .5; d["ydz"] = (d.y_day.sub(d.y_day.groupby(d.date).transform("mean"))).clip(-.2, .2) * 1e4
ctr = ["pos", "morn", "aft", "night", "kick", "fl", "rt", "lsp", "lme"]; o = []
for t, a in d.groupby("t"):
    a = a[["rD", "gz", "dz", "ydz"] + ctr].dropna()
    if len(a) < 300: continue
    X = np.c_[a.rD, a.gz, a.rD * a.gz, a.dz, a.rD * a.dz, a[ctr].rank(pct=True).sub(.5), np.ones(len(a))]; o.append(np.linalg.lstsq(X, a.ydz.values, rcond=None)[0][:5])
o = np.array(o); print("next day session, bp:", {n: f"{o[:, i].mean():.2f} ({o[:, i].mean() / o[:, i].std() * len(o) ** .5:.1f})" for i, n in enumerate(("dipole rank", "gap (sd)", "dipole x gap", "today's move (sd)", "dipole x today's move"))})
z = d.dropna(subset=["q", "gz", "ydz"]); z = z.assign(Q=z.q.astype(int), G=pd.cut(z.gz, [-9, -1, -.3, .3, 1, 9], labels=["gap down big", "down", "flat", "up", "gap up big"])); print("mean next day session in bp by dipole fifth (0 = top-heavy) and overnight gap"); print(z.groupby(["Q", "G"]).ydz.mean().unstack().round(1).to_string())
