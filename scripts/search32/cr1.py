"""Heat and quakes in credit: weekly bond returns after stock shocks, 2005-2012. Yields are averaged over customer buys and sells; a week is skipped before the return window."""
import numpy as np, pandas as pd, pathlib
from netspec.edge import quake as q
R = pathlib.Path("data/v2/raw/bonds"); S = pathlib.Path("scratch")
if not (S / "cusipname.parquet").exists():
    from podseven.data import connect
    pd.read_sql("select distinct permno::int, substr(ncusip,1,6) c6, ticker, namedt, nameendt from crsp.msenames where nameendt>='2004-06-01' and namedt<='2012-12-31' and shrcd in (10,11)", connect().connection.connection).to_parquet(S / "cusipname.parquet")
nm = pd.read_parquet(S / "cusipname.parquet"); nm["namedt"], nm["nameendt"] = pd.to_datetime(nm.namedt), pd.to_datetime(nm.nameendt)
ms = pd.read_parquet(R / "master.parquet"); ms = ms[(ms.r144 != "Y") & (ms.conv != "Y") & (ms["sub"] == "CORP")]; ms["fix"] = ms.ctype.fillna("").str.startswith("FX"); print(ms.ctype.value_counts().head(8).to_dict())
b = ms.drop_duplicates("cusip", keep="last").set_index("cusip")[["sym", "cpn", "mat", "grade", "ctype"]]; b["mat"] = pd.to_datetime(b.mat, errors="coerce"); b["cpn"] = pd.to_numeric(b.cpn, errors="coerce")
L = []
for y in range(2005, 2013):
    d = pd.read_parquet(R / f"day_{y}.parquet", columns=["cusip", "date", "side", "q", "y"]); d["date"] = pd.to_datetime(d.date); d = d[d.cusip.isin(b.index) & d.y.between(.1, 40)]; d["wk"] = d.date + pd.to_timedelta(4 - d.date.dt.weekday, unit="D")
    g = d.groupby(["cusip", "wk", "side"]).y.mean().unstack(); L.append(g)
g = pd.concat(L).groupby(level=[0, 1]).mean(); hs = ((g.B - g.S).abs() / 2).clip(0, .5); own = (g.iloc[:, 0] * 0 + 0); dif = (g["S"] - g["B"]).groupby(level=0).transform("median")
g["mid"] = np.where(g.B.notna() & g.S.notna(), (g.B + g.S) / 2, np.where(g.B.notna(), g.B + dif / 2, g.S - dif / 2)); w = g.reset_index()[["cusip", "wk", "mid", "B", "S"]].dropna(subset=["mid"]).join(b, on="cusip"); w["ttm"] = (w.mat - w.wk).dt.days / 365.25; w = w[w.ttm.between(1, 31)]
y = w.mid / 200; n = 2 * w.ttm; c = w.cpn.clip(0, 15) / 200; ann = (1 - (1 + y) ** -n) / y; P = c * ann + (1 + y) ** -n; w["dur"] = ((c / y * (ann - n * (1 + y) ** -n) + n * (1 + y) ** -n) / P / 2 / (1 + y)).clip(.5, 20)
w["c6"] = w.cusip.str[:6]; k = w[["cusip", "c6", "sym", "wk"]].merge(nm[["permno", "c6", "namedt", "nameendt"]], on="c6"); k = k[(k.wk >= k.namedt) & (k.wk <= k.nameendt)].drop_duplicates(["cusip", "wk"]); w = w.merge(k[["cusip", "wk", "permno"]], on=["cusip", "wk"]); print(len(w), w.cusip.nunique(), w.permno.nunique())
pv = w.pivot(index="wk", columns="cusip", values="mid").asfreq("W-FRI")
def fwd(a, h):                                                    # yield change from week a to a+h, last trade within one week
    f = pv.ffill(limit=1); return (f.shift(-a - h) - f.shift(-a)).stack().rename("dy")
for h in (4, 8):
    w = w.merge(fwd(1, h).reset_index().rename(columns={"dy": f"dy{h}"}), on=["cusip", "wk"], how="left"); w[f"r{h}"] = (-w.dur * w[f"dy{h}"] + w.mid * h / 52).clip(-40, 40)
D, names, M = q.moves(2003, 2012); X = q.states(D, names, M); ti = D.searchsorted(w.wk, side="right") - 1; ji = np.searchsorted(names, w.permno).clip(0, len(names) - 1); ok = names[ji] == w.permno; w, ti, ji = w[ok].copy(), ti[ok], ji[ok]
for c in ("h21", "h63", "h252", "s21", "s63", "s252", "shock", "last", "month", "year"): w[c] = X[c][ti, ji]
w.to_parquet(S / "cr1.parquet"); print(w[["mid", "dur", "ttm", "r4", "r8"]].describe().round(2).to_string()); print("half spread in price %", round(float(((w.B - w.S).abs() / 2 * w.dur).median()), 3))
