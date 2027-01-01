"""I/B/E/S pulls (US EPS): monthly consensus (statsum, FY1 and next quarter) and quarterly actuals. Seal-checked."""
import pandas as pd

from . import seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "ibes"


def pull(y0, y1):
    seal.check(f"{y0}-01-01", f"{y1}-12-31")
    from podseven.data import connect, query
    db = connect()
    s = query(db, f"""select ticker, statpers, fpi, meanest, medest, numest, stdev, fpedats from ibes.statsum_epsus
                       where measure='EPS' and fpi in ('1','6') and statpers between '{y0}-01-01' and '{y1}-12-31'""",
                   date_cols=["statpers", "fpedats"])
    a = query(db, f"""select ticker, pends, anndats, anntims, actdats, acttims, value from ibes.actu_epsus
                       where pdicity='QTR' and measure='EPS' and anndats between '{y0}-01-01' and '{y1}-12-31'""",
                   date_cols=["pends", "anndats", "actdats"])
    db.close()
    s.to_parquet(RAW / f"statsum_{y0}_{y1}.parquet")
    a.to_parquet(RAW / f"actu_{y0}_{y1}.parquet")
    return s, a


def load(kind, y0, y1):
    seal.check(f"{y0}-01-01", f"{y1}-12-31")
    return pd.read_parquet(RAW / f"{kind}_{y0}_{y1}.parquet")
