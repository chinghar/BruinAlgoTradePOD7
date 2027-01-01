"""Daily trade averages for less traded stocks ($3M to $20M on the day), 2004-2012, to widen the universe. One file a year."""
import sys; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; import time
R=Path('data/v2/raw/micro'); C="cprc csize oprc osize vw_price_m avg_price_m total_dollar_m total_n_trades_m total_vol_m".split()
for y in range(int(sys.argv[1]),int(sys.argv[2])+1):
    f=R/f"s{y}.parquet"
    if f.exists(): continue
    for a in range(5):
        try:
            t=time.time(); c=con(); d=pd.read_sql(f"select date, sym_root sym, {', '.join(f'{x}::real {x}' for x in C)} from taqm_{y}.wrds_iid_{y} where total_dollar_m>3e6 and total_dollar_m<=2e7 and sym_suffix is null",c,parse_dates=["date"]); n=pd.read_sql(f"select permno,namedt,nameendt,ticker,exchcd from crsp.dsenames where namedt<='{y}-12-31' and nameendt>='{y}-01-01' and ticker is not null and shrcd in (10,11) and exchcd in (1,2,3)",c,parse_dates=["namedt","nameendt"]); c.close(); break
        except Exception as e: print(y,str(e)[:100],flush=True); time.sleep(15)
    d=d.merge(n,left_on="sym",right_on="ticker"); d=d[(d.date>=d.namedt)&(d.date<=d.nameendt)].drop(columns=["namedt","nameendt","ticker","sym"]).drop_duplicates(["date","permno"],keep=False); d.to_parquet(f); print(y,len(d),round(len(d)/252),round(time.time()-t),flush=True)
