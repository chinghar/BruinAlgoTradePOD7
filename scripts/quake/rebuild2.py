"""Rebuild random second-month straddles of the test years from raw quotes and raw stock prices with separate code: one straddle at a time, as a cash account. Usage: rebuild2.py [number a group]"""
import math, pathlib, sys
import numpy as np, pandas as pd

RAW = pathlib.Path(__file__).resolve().parents[2] / "data/v2/raw"; N = lambda x: .5 * (1 + math.erf(x / 2 ** .5)); COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 150; link = pd.read_parquet(RAW / "vol/link.parquet")


def europe(r):
    x = pd.read_parquet(RAW / f"quake_eu/{r.date:%Y%m%d}.parquet"); x = x[(x.s == r.permno) & (x.fri == r.fri)]; a = x[x.cp == "C"].merge(x[x.cp == "P"], on=["x", "k"], suffixes=("", "p")); a["far"] = (np.log(a.k / a.u)).abs(); a = a[a.far < .05]; a["mid"] = (a.bid + a.ask + a.bidp + a.askp) / 2; a["hs"] = (a.ask - a.bid + a.askp - a.bidp) / 2 / a.mid; a = a[a.x == a.loc[a.hs.idxmin(), "x"]]; return a.loc[a.far.idxmin()], None


def others(r):
    x = pd.read_parquet(RAW / f"quake_far/{r.date:%Y%m%d}.parquet"); s = link[(link.permno == r.permno) & (link.sdate <= r.date) & (link.edate >= r.date)]; x = x[x.secid.isin(s.secid[s.score == s.score.min()])]; a = x[x.cp == "C"].merge(x[x.cp == "P"], on=["secid", "k"], suffixes=("", "p")); S = abs(P[2][r.permno][0][r.date]); a["u"] = S; a["far"] = (np.log(a.k / S)).abs(); a["mid"] = (a.bid + a.ask + a.bidp + a.askp) / 2; a["hs"] = (a.ask - a.bid + a.askp - a.bidp) / 2 / a.mid; return a.loc[a.far.idxmin()], S


def prices(g, names):
    """{name: (price by day, {day: (price move, total return)})} from the raw files."""
    o = {}
    if g == 1:
        d = pd.concat([pd.read_parquet(RAW / f"quake_eu/global_{y}.parquet") for y in range(2012, 2024)]); n = d.groupby("date").size(); cal = sorted(n.index[n > 150]); d = d[d.s.isin(names) & d.date.isin(cal)].drop_duplicates(["s", "date"], keep="last").sort_values("date")
        for s, x in d.groupby("s"):
            tr = x.tr.ffill().fillna(1).to_numpy(); p = (x.px / x.aj).to_numpy(); t = list(x.date); o[s] = (dict(zip(t, x.px)), {t[i]: (p[i] / p[i - 1] - 1, p[i] * tr[i] / p[i - 1] / tr[i - 1] - 1) for i in range(1, len(t))})
    else:
        d = pd.concat([pd.read_parquet(RAW / f"kick/crsp_others_{y}.parquet", columns=["permno", "date", "prc", "ret"]) for y in range(2012, 2025)]); cal = sorted(d.date.unique()); d = d[d.permno.isin(names)].drop_duplicates(["permno", "date"]).sort_values("date")
        for s, x in d.groupby("permno"):
            p = x.prc.abs().to_numpy(); t = list(x.date); r = x.ret.to_numpy(); o[s] = (dict(zip(t, p)), {t[i]: (p[i] / p[i - 1] - 1, r[i]) for i in range(1, len(t))})
    return cal, None, o


P, out = {}, []
for g, f, find in ((1, "eu", europe), (2, "others", others)):
    Z = pd.read_parquet(RAW / f"quake_panels/far_{f}_test.parquet"); R = Z.sample(COUNT, random_state=11); cal, _, P[g] = prices(g, set(R.permno)); cal = pd.DatetimeIndex(cal)
    for r in R.itertuples():
        a, _ = find(r); iv = (a.iv + a.ivp) / 2; D = cal[(cal >= r.date) & (cal <= r.fri)]; S, held, cash, moves = float(a.u), 0., -float(a.mid), P[g][r.permno][1]
        for i, t in enumerate(D):
            if i:
                px, tot = moves.get(t, (0., 0.)); tot = 0. if tot != tot else tot; px = tot if not abs(math.log1p(tot) - math.log1p(px)) < .1 else px; cash += held * S * (tot - px); S *= 1 + px
            left = max((D[-1] - t).days, 1e-9) / 365; v = iv * left ** .5; want = -(2 * N(math.log(S / a.k) / v + v / 2) - 1)
            new = 0. if i == len(D) - 1 else want if i == 0 or abs(want - held) > .4 else held; cash -= (new - held) * S; held = new
        out.append((g, r.y, (cash + abs(S - a.k)) / a.mid, r.hs, a.hs))
o = pd.DataFrame(out, columns=["g", "panel", "rebuilt", "spread", "spread rebuilt"]); o["gap"] = (o.panel - o.rebuilt).abs(); print(o.groupby("g").agg(n=("gap", "size"), worst=("gap", "max"), median=("gap", "median"), above=("gap", lambda x: (x > .005).sum())).round(6).to_string()); print("largest gap in spread", (o.spread - o["spread rebuilt"]).abs().max().round(6)); print(o[o.gap > .005].round(4).to_string())
