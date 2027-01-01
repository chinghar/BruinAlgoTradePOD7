"""Panel of European index futures (front contract, settlement to settlement) with cash open/high/low/close, and a first atlas of one-day-ahead skill. Design years only."""
import numpy as np, pandas as pd
O = "data/v2/raw/futures_eu/"; d = pd.read_parquet(O + "design.parquet"); d["ttm"] = (d.expiration - d.date).dt.days
M = {504880: "ESTX50", 506496: "DAX", 506497: "CAC", 506528: "FTSE", 702263: "OMX", 506534: "AEX", 506522: "SMI", 701057: "MIB", 724174: "IBEX", 506552: "BEL", 500090: "HEX", 500705: "MDAX", 509690: "TECDAX", 504861: "STX50"}
def front(i, lo=5, hi=130):
    x = d[d.id == i]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))); x["gap"] = x.groupby("fut").date.transform(lambda p: p.diff().dt.days); x.loc[x.gap > 6, "r"] = np.nan; x = x[x.ttm.between(lo, hi)].sort_values(["date", "ttm"]); v = x.groupby("date").vol.sum(); x = x.drop_duplicates("date").set_index("date"); return x.r.clip(-.2, .2), v
R, V = {}, {}
for i, n in M.items(): R[n], V[n] = front(i)
R, V = pd.DataFrame(R), pd.DataFrame(V); R = R[R.notna().sum(axis=1) >= 2]; V = V.reindex(R.index)
p = pd.read_parquet(O + "cash_om.parquet"); p = p[(p.c > 0) & p.id.isin(M)]; p["good"] = (p.h > p.l) & (p.o > 0) & (p.c <= p.h * 1.0005) & (p.c >= p.l * .9995) & (p.h / p.l < 1.3); p = p.sort_values(["good", "v"], ascending=False).drop_duplicates(["id", "date"]); p["name"] = p.id.map(M)
P = {k: p.assign(x=p[k].where(p.good | (k == "c"))).pivot(index="date", columns="name", values="x").reindex(R.index)[list(M.values())] for k in "ohlc"}
if __name__ == "__main__":
    print(R.shape, R.index[0].date(), "share of days with a bar", P["h"].notna().mean().round(2).to_dict()); print("by year", P["h"][["DAX", "FTSE", "CAC", "ESTX50", "SMI", "OMX", "MIB", "IBEX", "AEX"]].notna().groupby(R.index.year).mean().round(2).to_string())
    c = np.log(P["c"]); rc = c.diff().clip(-.2, .2); print("corr futures with cash return, same day", {n: round(R[n].corr(rc[n]), 3) for n in R}); print("futures on cash, next day", {n: round(R[n].shift(-1).corr(rc[n]), 3) for n in R})
    ibs = (P["c"] - P["l"]) / (P["h"] - P["l"]) - .5; rng = np.log(P["h"] / P["l"]); sd = R.rolling(60, min_periods=30).std(); z = lambda k: R.rolling(k, min_periods=max(1, k // 2)).sum() / sd / k ** .5; on = np.log(P["o"] / P["c"].shift(1)) / sd; day = np.log(P["c"] / P["o"]) / sd; vr = np.log(V / V.rolling(60, min_periods=30).median()).clip(-3, 3)
    sig = {"ibs": ibs, "range": rng / rng.rolling(60, min_periods=30).mean() - 1, "ibs*range": ibs * rng / sd, "overnight": on, "day": day, "volume": vr, "r1": z(1), "r1*volume": z(1) * vr} | {f"r{k}": z(k) for k in (2, 3, 5, 10, 21, 63, 126, 252)}
    Y = (R.shift(-1) / sd).clip(-6, 6); Y2 = Y.shift(-1); L = ["ESTX50", "DAX", "CAC", "FTSE", "OMX", "AEX", "SMI", "MIB", "IBEX"]
    def t(a): a = a.dropna(); return a.mean() / a.std() * len(a) ** .5
    def book(x, Y, rv):
        x, Y = x[L], Y[L]; k = x.notna() & Y.notna(); x, Y = x.where(k), Y.where(k)
        if rv: x, Y = x.sub(x.mean(axis=1), axis=0), Y.sub(Y.mean(axis=1), axis=0)
        else: x = x - x.expanding(250).mean().shift(1)
        w = x.div(x.abs().rolling(250, min_periods=60).mean().shift(1)).clip(-3, 3); g = (w * Y).sum(axis=1) / k.sum(axis=1).clip(lower=3); g = g[k.sum(axis=1) >= 3]; tr = (w.diff().abs().sum(axis=1) / w.abs().sum(axis=1)).mean(); s = lambda a: a.mean() / a.std() * 252 ** .5; return f"{s(g):+.2f} [{s(g[:'2007-06']):+.2f} {s(g['2007-07':]):+.2f}] turn {tr:.1f}"
    print("gross annual Sharpe, sign as is: directional next day | day after | relative next day | day after")
    for n, x in sig.items(): print(f"{n:10s}", book(x, Y, 0), "|", book(x, Y2, 0), "|", book(x, Y, 1), "|", book(x, Y2, 1))
