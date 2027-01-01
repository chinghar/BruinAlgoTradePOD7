"""Values the positions of version 2 with auction prints from TAQ alone (print to next print), instead of CRSP or Compustat returns. Usage: prints.py FIRSTYEAR LASTYEAR"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

a, b = int(sys.argv[1]), int(sys.argv[2]); K = "data/v2/raw/kick/"; CAP = 5e7
t = pd.read_parquet(f"{K}trades_{a}_{b}.parquet"); t["day"] = pd.to_datetime(t.day)
q = pd.concat([pd.read_parquet(f"{K}iid_{s}{y}.parquet", columns=["date", "permno", "sym", "cprc", "cb", "ca"]) for s in ("", "others_") for y in range(a, b + 1)]).drop_duplicates(["permno", "date"]).sort_values(["permno", "date"]); q["date"] = pd.to_datetime(q.date); D = np.sort(q.date.unique()); q["i"] = np.searchsorted(D, q.date); g = q.groupby("permno"); q["mid"] = (q.cb + q.ca) / 2
ok = (g.i.shift(-1) == q.i + 1) & (g.sym.shift(-1) == q.sym); q["tq"] = (g.cprc.shift(-1) / q.cprc - 1).where(ok); q["mq"] = (g.mid.shift(-1) / q.mid - 1).where(ok)
z = t.merge(q[["permno", "date", "sym", "tq", "mq"]], left_on=["permno", "day"], right_on=["permno", "date"], how="left"); has = z.tq.notna(); e = z.y - z.tq; w = z.q.abs(); same = e.abs() < 2e-4
print(f"positions {len(z)}; with two TAQ prints {w[has].sum() / w.sum():.1%} of dollars; return equal within 2 bp {w[has & same].sum() / w[has].sum():.1%} of those dollars")
x = z[has]; d = x.q * (x.y - x.tq); big = x.assign(d=d, dy=x.y - x.tq).reindex(d.abs().sort_values(ascending=False).index); print("largest differences, $k:"); print(big.head(12).assign(d=lambda u: (u.d / 1e3).round(1), q=lambda u: (u.q / 1e3).round(), y=lambda u: u.y.round(4), tq=lambda u: u.tq.round(4))[["day", "sym", "permno", "q", "y", "tq", "d"]].to_string(index=False))
small = x.dy if "dy" in x else (x.y - x.tq); drop = small.abs() > .2  # splits: the raw print jumps by the ratio
e = pd.read_csv(f"reports_kick/daily2_{ {2010: 'design', 2013: 'test', 2025: 'last'}[a]}.csv", index_col=0, parse_dates=True)["both FULL"]
for n, r in (("files used by the engine", x.y), ("TAQ prints (dividends missing, splits left out)", x.tq.where(~drop, x.y)), ("midpoint to midpoint at 16:00, so without the gain from the kick itself", x.mq.where(~drop & x.mq.notna(), x.y))):  # costs and hedge as in the engine
    gap = (x.q * (x.y - r)).groupby(x.day).sum() / CAP; gap.index = [D[min(np.searchsorted(D, u) + 1, len(D) - 1)] for u in gap.index]; v = e - gap.reindex(e.index).fillna(0.0); m = v.groupby(v.index.to_period("M")).sum(); print(f"{n}: net Sharpe {v.mean() / v.std() * 252 ** .5:.2f} daily, {m.mean() / m.std() * 12 ** .5:.2f} monthly, {v.mean() * 252:.2%} a year")
c = x.groupby("sym").apply(lambda u: (u.q * u.y - u.cost).sum()).sort_values() / 1e6; print("best 8, $M", c.tail(8).round(2).to_dict(), "| worst 8", c.head(8).round(2).to_dict(), "| total", round(c.sum(), 2))
