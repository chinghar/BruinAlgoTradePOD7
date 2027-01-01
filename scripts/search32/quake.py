"""After a large one-day move: does the shape of activity before it (foreshocks) tell fading from lasting? US top 1500, 2004-2012."""
import numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).parent; L = lambda n: pd.read_parquet(O / f"{n}.parquet").loc["2003-06":].astype("float32")
r, me, prc, to = L("r"), L("me"), L("prc"), L("to"); D, I = r.index, r.columns
q = pd.concat([pd.read_parquet(f"data/v2/raw/kick/iid_{y}.parquet", columns=["date", "permno", "ob", "oa", "cb", "ca"]) for y in range(2004, 2013)]).drop_duplicates(["date", "permno"]); g = lambda c: q.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=I).astype("float32")
o = (g("ob") + g("oa")) / 2; gap = (1 + r) * (o / prc) - 1                       # overnight part of the day's return
ok = (me.shift(1).rank(axis=1, ascending=False) <= 1500) & (prc.shift(1) >= 5) & r.notna(); mk = r.where(ok).mean(axis=1); e = r.sub(mk, axis=0); sd = e.rolling(60, min_periods=40).std().shift(1).clip(lower=.006); z = e / sd
lt = np.log(to.where(to > 0)); av = lt - lt.rolling(60, min_periods=40).median().shift(1); fore = av.rolling(5).mean().shift(1); fsd = z.abs().rolling(5).mean().shift(1); main = av
ge = gap.sub(gap.where(ok).mean(axis=1), axis=0); share = (ge / e).clip(-1, 2)
le = np.log1p(e.clip(-.9, 3)).fillna(0).cumsum(); ahead = {h: (le.shift(-h) - le) for h in (1, 2, 5, 10, 20)}
m = (z.abs() > 4) & ok; ev = pd.DataFrame({"z": z.where(m).stack().dropna()}); pick = lambda x: x.stack().reindex(ev.index)
for n, x in (("fore", fore), ("fsd", fsd), ("vol", main), ("gapshare", share), ("me", me)): ev[n] = pick(x)
for h, x in ahead.items(): ev[h] = np.sign(ev.z) * pick(x) * 1e4                     # bp in the direction of the shock
# earnings days from the reports file
a = pd.read_parquet("data/v2/raw/ibes/actu_1997_2024.parquet"); print(a.columns.tolist()); ev = ev.dropna(subset=["fore", "vol"]); d0 = ev.index.get_level_values(0); print("events", len(ev), "a year", len(ev) / 9)
def show(name, k):
    out = []
    for lab, s in ev.groupby(k):
        by = s[[1, 2, 5, 10, 20]].groupby(s.index.get_level_values(0)).mean(); out.append([name, lab, len(s), *s[[1, 2, 5, 10, 20]].mean().round(1), *(by.mean() / by.std() * len(by) ** .5).round(1)])
    print(pd.DataFrame(out, columns=["split", "bin", "n", *[f"+{h}" for h in (1, 2, 5, 10, 20)], *[f"t{h}" for h in (1, 2, 5, 10, 20)]]).to_string(index=False))
show("sign", np.sign(ev.z)); show("foreshock volume", pd.qcut(ev.fore, 5, labels=False)); show("foreshock size", pd.qcut(ev.fsd, 5, labels=False)); show("volume on the day", pd.qcut(ev.vol, 5, labels=False)); show("overnight share", pd.qcut(ev.gapshare.fillna(.5), 5, labels=False, duplicates="drop"))
ev["endo"] = (ev.fore.rank(pct=True) - ev.vol.rank(pct=True) - ev.gapshare.fillna(.5).rank(pct=True)); show("inside minus outside", pd.qcut(ev.endo, 10, labels=False)); show("inside x sign", pd.qcut(ev.endo, 5, labels=False).astype(str) + np.where(ev.z > 0, " up", " down"))
ev.to_parquet(O / "quakes.parquet")
