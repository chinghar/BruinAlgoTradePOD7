"""E14 (I3): analyst signals, monthly, liquid universes, 1998-2024.
REV_k: sum of month-to-month changes in FY1 consensus over the last k months (same fiscal year only) / price.
SUE: last quarterly actual announced in the last 3 months minus the last next-quarter consensus dated before the
announcement for that quarter, / price. DISP: -stdev/|mean| FY1. All dated <= month-end t (statpers, anndats)."""
import numpy as np, pandas as pd
from netspec.edge import panel, stocks, bt, ibes

s = ibes.load("statsum", 1997, 2024)
a = ibes.load("actu", 1997, 2024)
lk = pd.read_parquet(ibes.RAW / "ibcrsphist.parquet")
lk = lk[lk["score"] <= 2]
p = panel.load("late")
p["pct"] = stocks.nyse_pct(p)
W = {c: stocks.wide(p, c) for c in ["ret", "prc", "pct", "me"]}
R = W["ret"]


def to_permno(df, date_col):
    m = df.merge(lk[["ticker", "permno", "sdate", "edate"]], on="ticker")
    m = m[(m[date_col] >= m["sdate"]) & (m[date_col] <= m["edate"])]
    return m.drop(columns=["sdate", "edate"])


# FY1 consensus, one row per permno-month (last statpers in month)
f1 = s[s["fpi"] == "1"].copy()
f1["month"] = f1["statpers"] + pd.offsets.MonthEnd(0)
f1 = to_permno(f1, "statpers").sort_values("statpers").groupby(["permno", "month"]).last().reset_index()
f1 = f1.sort_values(["permno", "month"])
same = (f1["fpedats"] == f1.groupby("permno")["fpedats"].shift(1)) & (f1["month"] - f1.groupby("permno")["month"].shift(1) <= pd.Timedelta(days=31))
f1["dmean"] = np.where(same, f1["meanest"] - f1.groupby("permno")["meanest"].shift(1), 0.0)
D = f1.pivot(index="month", columns="permno", values="dmean").reindex(index=R.index, columns=R.columns)
P = W["prc"]
rev1 = D / P.shift(1)
rev3 = (D.fillna(0).rolling(3).sum()) / P.shift(3)
disp = -(f1.assign(d=f1["stdev"] / f1["meanest"].abs().clip(lower=0.01)).pivot(index="month", columns="permno", values="d")
         .reindex(index=R.index, columns=R.columns))
# SUE
q = s[s["fpi"] == "6"][["ticker", "statpers", "meanest", "fpedats"]]
a2 = a.dropna(subset=["value"]).merge(q, left_on=["ticker", "pends"], right_on=["ticker", "fpedats"])
a2 = a2[a2["statpers"] < a2["anndats"]].sort_values("statpers").groupby(["ticker", "pends", "anndats"]).last().reset_index()
a2["surp"] = a2["value"] - a2["meanest"]
a2 = to_permno(a2, "anndats")
a2["month"] = a2["anndats"] + pd.offsets.MonthEnd(0)
sp = a2.sort_values("anndats").groupby(["permno", "month"])["surp"].last().unstack(0).reindex(index=R.index, columns=R.columns)
sue = (sp.ffill(limit=2)) / P   # surprise from the last 3 months (announcement month + 2)
F = stocks.factors_monthly()
res = []
for un, el, bps in [("nyse20", (W["prc"] >= 5) & (W["pct"] >= 0.2), 10), ("nyse50", (W["prc"] >= 5) & (W["pct"] >= 0.5), 10)]:
    for sn, S in [("rev1", rev1), ("rev3", rev3), ("sue", sue), ("disp", disp)]:
        S = S.copy(); S.loc[S.index < "1998-01-01"] = np.nan
        for wt in ["ew", "vw"]:
            for hold in [1, 3]:
                w = stocks.book(S, el & S.notna() & R.notna(), 0.2, W["me"] if wt == "vw" else None)
                if hold == 3: w = (w + w.shift(1).fillna(0) + w.shift(2).fillna(0)) / 3
                r, o = stocks.evaluate(w, R, F, bps)
                res.append(dict(univ=un, sig=sn, wt=wt, hold=hold, **{k: v for k, v in r.items() if k != "betas"}, b_mom=r["betas"]["Mom"]))
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
bt.log({"id": "E14", "family": "I3 analyst signals (IBES)", "desc": "FY1 revisions (1m, 3m, same fiscal year, /price), SUE vs pre-announcement next-quarter consensus (/price, 3-month window), dispersion; quintile L/S; NYSE pct>=20%/50%; EW/VW; hold 1 or 3 overlapping; 10bps; alpha FF5+Mom+ST_Rev; 1998-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
