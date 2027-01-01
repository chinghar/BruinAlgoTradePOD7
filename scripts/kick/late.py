"""Held-back feed, 2025-2026, in the same files as the earlier years: 2025 from CRSP version 2, 2026 from Compustat daily prices, both joined to the WRDS intraday table. Downloads only; prints checks of the join, no signal and no profit."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from netspec.edge import kick as k
from podseven.data import connect, query

EX = {"N": 1, "A": 2, "Q": 3, "R": 4, "B": 5}; EX2 = {11: 1, 12: 2, 14: 3, 17: 4, 21: 5}; COLS = ["permno", "date", "prc", "ret", "vol", "shrout"]


def iid(db, y):
    return query(db, f"""select date, sym_root sym, nbb_after_open::real ob, nbo_after_open::real oa, nbb_1pm::real mb, nbo_1pm::real ma, nbb_4pm::real cb, nbo_4pm::real ca, cprc::real cprc, csize::real csize, oprc::real oprc, osize::real osize,
        total_dollar_m::real dv, buy_dv_lr::real buy, sell_dv_lr::real sell from taqm_{y}.wrds_iid_{y} where total_dollar_m > 1e7 and sym_suffix is null and nbb_4pm > 0 and nbo_4pm > nbb_4pm""", ["date"])


def save(y, d, r):
    for kind, tag in (("stocks", ""), ("others", "others_")):
        a = d[d.kind == kind].drop_duplicates(["date", "sym"], keep=False); b = r[r.permno.isin(a.permno.unique())]; a.drop(columns="kind").to_parquet(k.RAW / f"iid_{tag}{y}.parquet"); b[COLS].to_parquet(k.RAW / f"crsp_{tag}{y}.parquet"); print(y, kind, "rows", len(a), "securities", a.permno.nunique(), flush=True)


db = connect()
c = query(db, """select permno, dlycaldt date, ticker sym, abs(dlyprc) prc, dlyret ret, dlyvol vol, shrout, primaryexch, sharetype, securitytype, securitysubtype, usincflg, issuertype, siccd from crsp.dsf_v2 where dlycaldt between '2025-01-01' and '2025-12-31' and primaryexch in ('N','A','Q','R','B')
    and permno in (select permno from crsp.dsf_v2 where dlycaldt between '2025-01-01' and '2025-12-31' group by permno having max(abs(dlyprc) * dlyvol) > 1.5e7)""", ["date"])
us = (c.securitytype == "EQTY") & (c.securitysubtype == "COM") & (c.sharetype == "NS") & (c.usincflg == "Y") & c.issuertype.isin(["CORP", "ACOR"]) & c.primaryexch.isin(["N", "A", "Q"]); c["kind"] = np.where(us, "stocks", "others"); c["exchcd"] = c.primaryexch.map(EX)
q = iid(db, 2025).merge(c[["permno", "date", "sym", "exchcd", "siccd", "kind"]], on=["date", "sym"]); save(2025, q, c)

s = query(db, """select gvkey, iid, datadate date, tic, prccd, ajexdi, coalesce(trfd, 1) trfd, cshtrd, cshoc, exchg, tpci, fic from comp.secd where datadate between '2025-12-01' and '2026-12-31' and curcdd = 'USD' and exchg in (11, 12, 14, 17, 21) and prccd > 0
    and (gvkey, iid) in (select gvkey, iid from comp.secd where datadate between '2025-12-01' and '2026-12-31' and curcdd = 'USD' group by gvkey, iid having max(prccd * cshtrd) > 1.5e7)""", ["date"])
db2 = s.sort_values(["gvkey", "iid", "date"]).drop_duplicates(["gvkey", "iid", "date"]); v = db2.prccd / db2.ajexdi * db2.trfd; db2["ret"] = v / v.groupby([db2.gvkey, db2.iid]).shift() - 1; s = db2; last = pd.Timestamp("2025-12-31")
m = c[c.date == last][["permno", "sym", "prc", "kind"]].merge(s[s.date == last][["gvkey", "iid", "tic", "prccd"]], left_on="sym", right_on="tic"); m = m[(m.prc - m.prccd).abs() < .006].drop_duplicates("permno").drop_duplicates(["gvkey", "iid"]); print("linked", len(m), "of", (c.date == last).sum())
s = s.merge(m[["gvkey", "iid", "permno", "sym", "kind"]], on=["gvkey", "iid"], how="left"); new = s.permno.isna(); s.loc[new, "permno"] = 10 ** 6 + s[new].groupby(["gvkey", "iid"]).ngroup(); s["permno"] = s.permno.astype(int); s["kind"] = s.kind.fillna(pd.Series(np.where((s.tpci == "0") & (s.fic == "USA") & s.exchg.isin([11, 12, 14]), "stocks", "others"), s.index)); s["exchcd"] = s.exchg.map(EX2)
j = c[(c.date >= "2025-12-02")].merge(s[["permno", "date", "ret", "prccd"]], on=["permno", "date"], suffixes=("", "_c")); print("December 2025, both sources: same close", round(((j.prc - j.prccd).abs() < .006).mean(), 4), "same return within 1 bp", round(((j.ret - j.ret_c).abs() < 1e-4).mean(), 4), "rows", len(j))
s = s[s.date > last].rename(columns={"prccd": "prc", "cshtrd": "vol"}); s["shrout"] = s.cshoc / 1e3; s["siccd"] = 0; I = iid(db, 2026); db.close()
key = pd.concat([s.assign(sym=s.tic), s[s.sym.notna() & (s.sym != s.tic)]])[["permno", "date", "sym", "prc", "exchcd", "siccd", "kind"]]; q = I.merge(key, on=["date", "sym"]); q = q[(q.cprc - q.prc).abs() < .006].drop_duplicates(["date", "sym", "permno"]).drop(columns="prc"); print("2026 intraday rows", len(I), "matched with the same close", len(q)); save(2026, q, s)
