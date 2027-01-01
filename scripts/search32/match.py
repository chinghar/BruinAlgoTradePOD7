"""Match option names without an ISIN match to Compustat Global by price, then pull daily prices of all matched names."""
import sys, time; sys.path[:0] = ["src"]; from netspec.edge import quake_eu as eu; import numpy as np, pandas as pd; from concurrent.futures import ThreadPoolExecutor
R = eu.RAW; n = pd.read_parquet(R / "names.parquet"); c = n[n["it"] == 1]; k = pd.read_parquet(R / "gsec.parquet"); m = c.merge(k[["gvkey", "iid", "isin"]], on="isin"); m = m.sort_values("d").drop_duplicates("s", keep="last")[["s", "gvkey", "iid"]].assign(how="isin"); U = pd.read_parquet(R.parent / "quake_panels/eu_underlying.parquet"); u = U.sort_values("n").drop_duplicates(["s", "date"], keep="last"); miss = sorted(set(c.s) - set(m.s)); D = pd.Series(sorted(u.date.unique())); D = D[D.dt.day.between(8, 18) & (D.dt.month % 2 == 1)]; D = list(D.groupby(D.dt.to_period("M")).first()); t = time.time(); f = R / "snap.parquet"
if not f.exists():
    one = lambda d: eu.ask(f"select gvkey, iid, datadate d, curcdd cur, prccd::float8 p from comp_global_daily.g_secd where datadate = '{d.date()}' and prccd > 0 and curcdd in ('EUR','GBP','CHF','SEK','NOK','DKK','USD','PLN','HUF','CZK')")
    with ThreadPoolExecutor(5) as ex: pd.concat(ex.map(one, D), ignore_index=True).to_parquet(f, index=False)
P = pd.read_parquet(f); P["d"] = pd.to_datetime(P.d); print("snapshots", P.d.nunique(), "rows", len(P), round(time.time() - t), "s; names to match", len(miss)); H = []
for d, p in P.groupby("d"):
    x = u[(u.date == d) & u.s.isin(miss)]; p = p.sort_values("p"); v = p.p.to_numpy()
    for s, a in zip(x.s, x.u):
        for z in (1, 100, .01):
            i, j = np.searchsorted(v, [a * z * .997, a * z * 1.003]); H += [(s, g, q) for g, q in zip(p.gvkey.to_numpy()[i:j], p.iid.to_numpy()[i:j])]
H = pd.DataFrame(H, columns=["s", "gvkey", "iid"]).groupby(["s", "gvkey", "iid"]).size().rename("hit").reset_index(); H["of"] = H.s.map(u[u.date.isin(P.d.unique())].groupby("s").size()); H = H[(H.hit >= 3) & (H.hit >= .6 * H["of"])].sort_values("hit", ascending=False); top = H.groupby("s").hit.transform("max"); H = H[H.hit == top]; one = H.groupby("s").size(); print("matched by price", len(one), "with one candidate", int((one == 1).sum())); b = H.drop_duplicates("s")[["s", "gvkey", "iid"]].assign(how="price"); M = pd.concat([m, b], ignore_index=True); M.to_parquet(R / "match.parquet", index=False); print(M.how.value_counts().to_dict(), "left out", len(set(c.s) - set(M.s)))
names = c.sort_values("d").drop_duplicates("s", keep="last").set_index("s").issuer; print("left out:", names.reindex(sorted(set(c.s) - set(M.s))).head(40).tolist())
