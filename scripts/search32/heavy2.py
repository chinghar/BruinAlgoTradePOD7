"""Which trade-level version of the dipole predicts best? Sampled days only."""
import numpy as np, pandas as pd, glob, sys; sys.path.insert(0, 'scratch')
from pathlib import Path
from q import con
R = Path("data/v2/raw"); S = Path(__file__).parent; pd.set_option("display.width", 220); f = S / "names.parquet"
if not f.exists(): pd.read_sql("select permno,namedt,nameendt,ticker from crsp.dsenames where ticker is not null and shrcd in (10,11) and exchcd in (1,2,3)", con(), parse_dates=["namedt", "nameendt"]).to_parquet(f)
nm = pd.read_parquet(f); L = []
for x in sorted(glob.glob(str(R / "heavy/*.parquet"))):
    a = pd.read_parquet(x); dt = pd.Timestamp(Path(x).stem); a["date"] = dt; L.append(a)
a = pd.concat(L, ignore_index=True); print("days", a.date.nunique(), "rows", len(a)); a["v"] = a.v.astype(float); K = ["date", "s"]
def agg(b, by=K): return b.groupby(by)[["n", "v", "pv", "p", "l", "pl", "n5", "p5", "v5", "n2", "p2", "v2"]].sum()
al = agg(a); F = {}
def dip(g, w="v", pw="pv"): return np.log((g.p / g.n) / (g[pw] / g[w]))
F["all trades, shares"] = dip(al); F["all trades, log size"] = np.log((al.p / al.n) / (al.pl / al.l)); lit, off = agg(a[a.o == 0]), agg(a[a.o == 1]); F["exchange trades, shares"] = dip(lit); F["exchange trades, log size"] = np.log((lit.p / lit.n) / (lit.pl / lit.l)); F["off-exchange, shares"] = dip(off)
F["exchange average over off-exchange VWAP"] = np.log((lit.p / lit.n) / (off.pv / off.v)); F["exchange VWAP over off-exchange VWAP"] = np.log((lit.pv / lit.v) / (off.pv / off.v))
h = agg(a, K + ["h"]); h["pb"] = h.p / h.n; h["vb"] = h.v * h.pb; h["lb"] = h.l * h.pb; w = h.groupby(level=[0, 1])[["vb", "lb", "pv", "v", "pl", "l"]].sum(); F["inside half hours, shares"] = np.log((w.vb / w.v) / (w.pv / w.v)); F["between half hours, shares"] = np.log((al.p / al.n) / (w.vb / w.v)); F["inside half hours, log size"] = np.log((w.lb / w.l) / (w.pl / w.l)); F["between half hours, log size"] = np.log((al.p / al.n) / (w.lb / w.l))
sm = (al.p - al.p5) / (al.n - al.n5); F["small (<50k) over big average price"] = np.log(sm / (al.p5 / al.n5.where(al.n5 >= 3))); F["small (<200k) over very big"] = np.log(((al.p - al.p2) / (al.n - al.n2)) / (al.p2 / al.n2.where(al.n2 >= 3)))
e = agg(a[a.h <= 12]); F["before 15:30, shares"] = dip(e); F["before 15:30, log size"] = np.log((e.p / e.n) / (e.pl / e.l))
X = pd.DataFrame(F).replace([np.inf, -np.inf], np.nan).clip(-.03, .03).reset_index().merge(nm, left_on="s", right_on="ticker"); X = X[(X.date >= X.namedt) & (X.date <= X.nameendt)]
d = pd.read_parquet(S / "dip.parquet", columns=["date", "permno", "t", "y_night", "y_day", "y1", "y2_5", "D", "pos", "morn", "aft", "night", "kick", "fl", "rt", "lsp", "lme"]); X = X.merge(d, on=["date", "permno"]); ctr = ["pos", "morn", "aft", "night", "kick", "fl", "rt", "lsp", "lme"]; Y = ["y_night", "y_day", "y1", "y2_5"]; F["intraday file version"] = None
def fm(x, ctl=ctr):
    o = []
    for t, b in X.groupby("t"):
        b = b[x + Y + ctl].dropna()
        if len(b) < 200: continue
        Z = np.c_[b[x + ctl].rank(pct=True).sub(.5).values, np.ones(len(b))]; yy = b[Y].values; yy = np.clip(yy - yy.mean(0), -.1, .1); o.append(np.linalg.lstsq(Z, yy, rcond=None)[0][:len(x)].ravel())
    o = np.array(o) * 1e4; m, t = o.mean(0), o.mean(0) / o.std(0) * len(o) ** .5; return pd.DataFrame([[f"{m[i * 4 + j]:5.1f} ({t[i * 4 + j]:4.1f})" for j in range(4)] for i in range(len(x))], index=x, columns=Y)
print(pd.concat([fm(["D" if k == "intraday file version" else k]) for k in F]).to_string())
