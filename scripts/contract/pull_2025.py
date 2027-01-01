"""SPACs listed from 2019 on, through 2025, from CRSP's new format, saved in the layout ratchet.load(2025) reads. Then compared with the old file on 2023-2024 only."""
import pandas as pd
from netspec.edge import ratchet as rt, seal
from podseven.data import connect, query


def pull():
    db = connect()
    n = query(db, """select permno, secinfostartdt namedt, secinfoenddt nameendt, siccd, naics, ticker, upper(issuernm) comnam, securitytype, securitysubtype, sharetype from crsp.stksecurityinfohist
        where permno in (select permno from crsp.stksecurityinfohist group by permno having min(secinfostartdt) >= '2019-01-01') and secinfostartdt <= '2025-12-31' order by permno, secinfostartdt""", ["namedt", "nameendt"])
    kind = n.comnam.fillna("").str.contains(r"\bACQ(?:UISITION)?S?\b") | (n.siccd == 6770) | n.naics.astype(str).str.slice(0, 6).isin(["523910", "525990", "561499"])
    n["blank"] = kind & (n.securitytype == "EQTY") & (n.securitysubtype == "COM") & (n.sharetype == "NS")
    ids = n.groupby("permno").first().query("blank").index
    s = ",".join(str(int(i)) for i in ids)
    n[n.permno.isin(ids)].to_parquet(rt.RAW / "names_2025.parquet")
    query(db, f"select permno, dlycaldt date, dlyprc prc, dlyvol vol, dlyret ret, dlybid bid, dlyask ask from crsp.dsf_v2 where dlycaldt between '2019-01-01' and '2025-12-31' and dlydelflg <> 'Y' and permno in ({s})", ["date"]).to_parquet(rt.RAW / "dsf_2025.parquet")
    x = query(db, f"select permno, delistingdt dlstdt, delret dlret, delactiontype a from crsp.stkdelists where permno in ({s}) and delistingdt <= '2025-12-31'", ["dlstdt"])
    x["dlstcd"] = x.a.map({"MER": 200, "GEX": 300, "GLI": 400}).fillna(500).astype(int)  # the old file's code groups
    x.to_parquet(rt.RAW / "delist_2025.parquet")
    db.close()


if __name__ == "__main__":
    pull()
    M = rt.load(2025); assert M["days"][-1].year == 2025
    o = rt.backtest(M, rt.holdings(M), "2023-01-01", "2024-12-31")
    old = pd.read_csv(seal.ROOT / "reports_ratchet/test_monthly.csv", index_col=0, parse_dates=True)["2023":]
    print("SPACs found by listing year", pd.Series(M["days"][M["a"]].year).value_counts().sort_index().to_dict(), "last day", M["days"][-1].date())
    print("2023-2024 net %%: new %.2f old %.2f | correlation %.3f | held new %.0f old %.0f" % (o.net.sum() * 100, old.net.sum() * 100, o.net.corr(old.net), o.n.mean(), old.n.mean()))
