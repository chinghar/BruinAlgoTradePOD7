"""Opening and closing prices of foreign stocks for the second engine (reports_engine2/PREREG.md). Compustat Global daily; Canada from the North American file."""
import io
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import engine, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "foreign"
# currency: rough dollars per unit (only for the volume floor) and the lowest price allowed
CUR = {"JPY": (.0080, 500), "AUD": (.70, 5), "CAD": (.75, 5), "EUR": (1.10, 5), "CHF": (1.08, 5), "SEK": (.105, 30), "NOK": (.105, 30), "DKK": (.148, 30)}
HOME = {"JPN": "JPY", "AUS": "AUD", "CAN": "CAD", "DEU": "EUR", "NLD": "EUR", "FIN": "EUR", "CHE": "CHF", "SWE": "SEK", "NOR": "NOK", "DNK": "DKK"}
MARKET = {"JPN": ["JPN"], "AUS": ["AUS"], "CAN": ["CAN"], "EUR": ["DEU", "NLD", "CHE", "SWE", "NOR", "DNK", "FIN"]}


def _pull(a):
    """Every day of each ordinary share that traded at least $5 million on 20 days of the year."""
    loc, y = a
    from podseven.data import connect
    f = RAW / f"{loc}_{y}.parquet"
    if not f.exists():
        cur = HOME[loc]; can = loc == "CAN"; t = "comp.secd" if can else "comp_global_daily.g_secd"
        w = f"tpci = '0' and curcdd = '{cur}' and datadate between '{y}-01-01' and '{y}-12-31' and prccd > 0 and " + ("exchg = 7" if can else f"loc = '{loc}' and fic = '{loc}'")
        db = connect(); b = io.StringIO()
        q = f"""select gvkey, iid, datadate date, prcod::real open, prccd::float8 prc, prchd::real hi, prcld::real lo, ajexdi::float8 aj, trfd::float8 tr, cshtrd::float8 vol, cshoc::float8 sho, exchg, prcstd from {t} s
            where {w} and gvkey || iid in (select gvkey || iid from {t} where {w} and prccd * cshtrd > {5e6 / CUR[cur][0]} group by 1 having count(*) >= 20)"""
        with db.connection.connection.cursor() as c:
            c.copy_expert(f"copy ({q}) to stdout with csv header", b)
        db.close(); b.seek(0); d = pd.read_csv(b, dtype={"gvkey": str, "iid": str}, parse_dates=["date"]); d.to_parquet(f)
    d = pd.read_parquet(f, columns=["gvkey"]); return loc, y, len(d), d.gvkey.nunique()


def pull(y0, y1, locs, workers=3):
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_pull, [(c, y) for c in locs for y in range(y0, y1 + 1)]):
            print(*r, flush=True)


if __name__ == "__main__":
    pull(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:] or list(HOME))


# ---------------------------------------------------------------- panel
def sectors():
    f = RAW / "sic.parquet"
    if not f.exists():
        from podseven.data import connect, query
        db = connect(); query(db, "select gvkey, sic from comp.g_company union select gvkey, sic from comp.company").drop_duplicates("gvkey").to_parquet(f); db.close()
    return pd.to_numeric(pd.read_parquet(f).set_index("gvkey").sic, errors="coerce")


def read(loc, y0, y1):
    """One row per firm and day, main issue only (highest average dollar volume at home)."""
    d = pd.concat([pd.read_parquet(RAW / f"{loc}_{y}.parquet") for y in range(y0, y1 + 1)]).drop_duplicates(["gvkey", "iid", "date"]); usd, floor = CUR[HOME[loc]]
    d["dv"] = d.prc * d.vol.fillna(0) * usd; m = d.groupby(["gvkey", "iid"]).dv.sum().reset_index().sort_values("dv").drop_duplicates("gvkey", keep="last"); d = d.merge(m[["gvkey", "iid"]])
    d["traded"] = (d.vol > 0) & (d.prcstd != 5); d["tri"] = d.prc / d.aj.fillna(1) * d.tr.fillna(1); d["open"] = d.open.where((d.open > 0) & d.traded); d["cap"] = d.prc * d.sho.where(d.sho > 0) * usd; d["high_enough"] = d.prc >= floor; d["loc"] = loc
    t = d.groupby("date").traded.mean(); return d[d.date.isin(t[t > .6].index)]  # on a holiday the file repeats old prices


def load(market, y0, y1):
    """Panel of one market from the first day on which its liquid stocks have opening prices."""
    L = [read(c, y0, y1) for c in MARKET[market]]; D = sorted(set.intersection(*(set(d.date) for d in L))); d = pd.concat(L); d = d[d.date.isin(D)]; D = pd.DatetimeIndex(D); ids = pd.Index(sorted(d.gvkey.unique()))
    g = lambda c: d.pivot(index="date", columns="gvkey", values=c).reindex(index=D, columns=ids); tri, dv, op, prc, cap = (g(c).astype("float64") for c in ("tri", "dv", "open", "prc", "cap")); hi = g("high_enough").fillna(False).astype(bool)
    ret = tri / tri.shift() - 1; day = (prc / op - 1).where(lambda x: x.abs() < .6).where(ret.notna()).fillna(0.0).where(ret.notna()); night = (1 + ret) / (1 + day) - 1
    ok = (hi & (dv.fillna(0).rolling(21, min_periods=15).mean() >= 1e7) & (ret.notna().rolling(126).sum() >= 120)).shift(fill_value=False)
    P = dict(night=night, day=day, ok=ok, open=op.notna(), cap=np.log(cap.shift()), mom=np.log1p(ret.fillna(0)).rolling(252, min_periods=126).sum().shift())
    c = (op.notna() & ok).sum(axis=1) / ok.sum(axis=1); start = c[(c >= .9) & (c.rolling(21).median().shift(-20) >= .9)].index[0]; k = ok.loc[start:].any(); P = {a: b.loc[start:, k[k].index] for a, b in P.items()}
    ids = P["ok"].columns; home = d.drop_duplicates("gvkey").set_index("gvkey")["loc"].reindex(ids); return P | dict(days=P["ok"].index, ids=ids, sic=sectors().reindex(ids), home=home)


def exposures(P):
    E = engine.exposures(P); h = pd.get_dummies(P["home"]).to_numpy("float32"); return np.concatenate([E, np.broadcast_to(h, E.shape[:2] + h.shape[1:])], -1) if h.shape[1] > 1 else E


def factor_returns(P, E, least=40):
    """As engine.factor_returns, for markets with fewer stocks."""
    ok, out = P["ok"].to_numpy(), {}
    for k in ("night", "day"):
        y, R = P[k].to_numpy(), np.full((len(E), E.shape[2]), np.nan)
        for t in range(len(E)):
            i = np.flatnonzero(ok[t] & np.isfinite(y[t]))
            if len(i) > least:
                Z = E[t, i].astype(float); G = Z.T @ Z; R[t] = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), Z.T @ np.clip(y[t, i], -.25, .25))
        out[k] = R
    return out
