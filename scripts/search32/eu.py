"""European single-stock options (OptionMetrics Europe, tick quotes): pull and panel. Usage: eu.py pull y0 y1 | eu.py panel y0 y1 front|far"""
import sys, time, pathlib, threading; sys.path.insert(0, "src"); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
from netspec.edge import quake as q
RAW = pathlib.Path("data/v2/raw/quake_eu"); RAW.mkdir(exist_ok=True); K = pathlib.Path("data/v2/raw/quake_panels"); loc = threading.local()
def run(s):
    from podseven.data import connect
    for k in range(6):
        try:
            if not hasattr(loc, "c"): loc.c = connect().connection.connection
            return pd.read_sql(s, loc.c)
        except Exception as e: err = str(e)[:200]; loc.__dict__.pop("c", None); time.sleep(4 * (k + 1))
    raise RuntimeError(err)
def stocks(y):
    f = RAW / f"stock_{y}.parquet"
    if not f.exists():
        d = run(f"""select p.securityid::int s, p.exchange::int x, p.currency::int cur, p.date, p.closeprice::real px, p.totalreturn::real r, p.adjustmentfactor::real af, p.volume::float8 v from optionm_europe.security_price p join optionm_europe.security m using (securityid) where p.date between '{y}-01-01' and '{y}-12-31' and p.closeprice > 0 and p.volume > 0 and m.issuetype = 1 and p.securityid in (select distinct securityid from optionm_europe.option_history)"""); d["date"] = pd.to_datetime(d.date)
        d["val"] = d.v * d.px; g = d.groupby(["s", "x", "cur"]).agg(n=("v", "size"), v=("v", "median")).reset_index(); g["k"] = g.n * np.log1p(g.v); g = g.sort_values("k").drop_duplicates("s", keep="last"); d.merge(g[["s", "x", "cur"]], on=["s", "x", "cur"]).drop(columns="val").to_parquet(f, index=False)
    return pd.read_parquet(f)
def days(y0, y1): d = pd.concat([stocks(y) for y in range(y0, y1 + 1)]).groupby("date").size(); return pd.DatetimeIndex(d.index[d > 150])
def opt(a):
    d, f1, f2 = a; p = RAW / f"{d:%Y%m%d}.parquet"
    if p.exists(): return 0
    ex = ",".join(f"'{(f + pd.Timedelta(days=k)).date()}'" for f in (f1, f2) for k in (-1, 0, 1)); x = run(f"""select o.securityid::int s, o.exchange::int x, h.callput cp, (h.strike/1000)::real k, h.expiration e, o.bid::real bid, o.ask::real ask, o.impliedvolatility::real iv, o.volume::int vol, o.openinterest::int oi, o.underlyinglast::real u from optionm_europe.tick_option_price_{d.year} o join optionm_europe.option_history h using (optionid)
 where o.date = '{d.date()}' and abs(o.delta) between .3 and .7 and o.bid > 0 and o.ask > o.bid and o.underlyinglast > 0 and h.expiration in ({ex}) and h.startdate <= '{d.date()}'"""); x["e"] = pd.to_datetime(x.e); x["fri"] = np.where((x.e - f1).dt.days.abs() <= 1, f1, f2) if len(x) else pd.Series(dtype="datetime64[ns]"); x.to_parquet(p, index=False, compression="zstd"); return len(x)
def pull(y0, y1):
    t = time.time()
    with ThreadPoolExecutor(4) as ex: list(ex.map(stocks, range(y0 - 2, y1 + 1)))
    print("stocks", round(time.time() - t), flush=True); D = days(y0, y1); F = q.fridays(y0 - 1, y1 + 1); J = [(D[k], b, c) for a, b, c in zip(F[:-2], F[1:-1], F[2:]) for k in range(D.searchsorted(a, side="right"), D.searchsorted(b, side="right"))]
    with ThreadPoolExecutor(5) as ex: n = sum(ex.map(opt, J))
    print("days", len(J), "rows", n, round(time.time() - t), flush=True)
def moves(y0, y1):
    d = pd.concat([stocks(y) for y in range(y0, y1 + 1)]); d = d[d.date.isin(days(y0, y1))].drop_duplicates(["s", "date"]); px = d.pivot(index="date", columns="s", values="px"); R = d.pivot(index="date", columns="s", values="r"); af = d.pivot(index="date", columns="s", values="af"); last = px.ffill(limit=5); g = px / last.shift(1) - 1; R = R.where(R > -1).where(R.abs() < 3); R = R.where(R.notna(), g.where(g.abs() < .2)); g = g.where((np.log1p(R) - np.log1p(g)).abs() < .1, R); return R.index, R.columns.to_numpy(), dict(px=px.to_numpy("float32"), r=R.to_numpy("float32"), rx=np.nan_to_num(g.to_numpy("float32")), m=R.median(axis=1).to_numpy("float32"))
def pairs(x, names, d):
    x = x[x.s.isin(names)]; c, p = (x[x.cp == s] for s in "CP"); m = c.merge(p, on=["s", "x", "k", "fri"], suffixes=("", "_p")); m["off"] = np.log(m.k / m.u).abs(); m = m[m.off < .05]; m["mid"] = (m.bid + m.ask + m.bid_p + m.ask_p) / 2; m["hs"] = (m.ask - m.bid + m.ask_p - m.bid_p) / 2 / m.mid; m = m.sort_values("hs"); best = m.drop_duplicates("s")[["s", "x"]]; m = m.merge(best, on=["s", "x"]).sort_values("off").drop_duplicates("s"); return pd.DataFrame({"j": np.searchsorted(names, m.s), "k": m.k, "S": m.u.astype(float), "mid": m.mid, "hs": m.hs, "iv": np.where((m.iv > 0) & (m.iv_p > 0), (m.iv + m.iv_p) / 2, np.nan), "volume": np.minimum(m.vol, m.vol_p), "oi": np.minimum(m.oi, m.oi_p)}).reset_index(drop=True)
def panel(y0, y1, far, last):
    D, names, M = moves(y0, y1); q.reports = lambda D, n: pd.DataFrame({"i": pd.Series(dtype=int), "j": pd.Series(dtype=int), "day": pd.Series(dtype=int)}); X = q.states(D, names, M); rows, prev = [], None
    for f in sorted(RAW.glob("2*.parquet")):
        d = pd.Timestamp(f.stem)
        if d not in D: continue
        x = pd.read_parquet(f)
        if not len(x): continue
        fr = sorted(x.fri.unique()); up = [z for z in q.fridays(d.year, d.year + 1) if z >= d]; fri = up[1] if far else up[0]; x = x[x.fri == fri]; t = D.get_loc(d); end = D.searchsorted(fri, side="right") - 1; m = pairs(x, names, d) if len(x) else None; old, prev = prev, (fri, t, m.set_index("j").iv) if m is not None else None
        if m is None or old is None or old[:2] != (fri, t - 1) or end - t < 7 or fri > D[-1]: continue
        m["seen"] = old[2].reindex(m.j).to_numpy(); j = m.j.to_numpy(); m = m[(m.hs <= .125) & (m.iv > 0) & (m.seen > 0) & np.isfinite(X["h63"][t - 1, j]) & np.isfinite(X["h252"][t - 1, j])]; j = m.j.to_numpy()
        if len(m) < 30: continue
        rx, rt = M["rx"][t:end + 1][:, j].astype(float), np.nan_to_num(M["r"][t:end + 1][:, j]).astype(float); rx[0] = rt[0] = 0; S = m.S.to_numpy() * np.cumprod(1 + rx, 0); Dv = np.zeros(S.shape); Dv[1:] = S[:-1] * (rt - rx)[1:]; left = np.asarray((D[end] - D[t:end + 1]).days); mid = m.mid.to_numpy(); pay, tr = q.hedged(S, Dv, m.k.to_numpy(), m.iv.to_numpy(), left, q.BAND); w = np.nan_to_num(np.clip(M["r"][t + 1:end + 1][:, j], -.5, .5)); n = len(j)
        rows.append(pd.DataFrame({c: X[c][t - 1, j] for c in ("h21", "h63", "h252", "s21", "s63", "s252", "shock", "last", "month", "year")} | dict(t=int(f.stem), date=d, fri=fri, permno=names[j], n=end - t, y=pay / mid - 1, hs=m.hs.to_numpy(), traded=tr / mid, lev=m.S.to_numpy() / mid, mid=mid, iv=np.log(m.seen.to_numpy()), volume=m.volume.to_numpy(), oi=m.oi.to_numpy(), next=120., due=False, quake=3., rv=.5 * np.log(np.maximum((w ** 2).mean(0) * 252, 1e-4)))))
    Z = pd.concat(rows, ignore_index=True); Z["h21"] = Z.h21.fillna(Z.h63); Z["p_h21"], Z["p_h63"] = Z.h21, Z.h63; Z = Z[Z.fri <= last]; Z.to_parquet(K / f"eu_{'far' if far else 'front'}_{y0}_{y1}.parquet", index=False); return Z
if __name__ == "__main__":
    if sys.argv[1] == "pull": pull(int(sys.argv[2]), int(sys.argv[3]))
    else: Z = panel(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "far", sys.argv[5]); print(Z.groupby(Z.fri.dt.year).agg(n=("y", "size"), y=("y", "mean"), sd=("y", "std"), hs=("hs", "median"), tr=("traded", "median"), names=("permno", "nunique"), days=("t", "nunique")).round(3).T.to_string())
