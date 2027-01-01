import sys; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path
R=Path('data/v2/raw/micro')
C="avg_buy_price_lr avg_sell_price_lr buyvol_lr sellvol_lr avg_buy_price_inst20k avg_sell_price_inst20k buynumtrades_inst20k sellnumtrades_inst20k buyvol_inst20k sellvol_inst20k buynumtrades_inst50k sellnumtrades_inst50k buyvol_inst50k sellvol_inst50k buynumtrades_retail sellnumtrades_retail buyvol_retail sellvol_retail".split()
c=con()
for y in range(int(sys.argv[1]),int(sys.argv[2])+1):
    f=R/f"x{y}.parquet"
    if f.exists(): continue
    m=pd.read_parquet(R/f"{y}.parquet",columns=['date','permno']); d=pd.read_sql(f"select date, sym_root sym, {', '.join(f'{x}::real {x}' for x in C)} from taqm_{y}.wrds_iid_{y} where total_dollar_m>2e7 and sym_suffix is null and nbb_4pm>0 and nbo_4pm>nbb_4pm",c,parse_dates=["date"])
    n=pd.read_sql(f"select permno,namedt,nameendt,ticker from crsp.dsenames where namedt<='{y}-12-31' and nameendt>='{y}-01-01' and ticker is not null and shrcd in (10,11) and exchcd in (1,2,3)",c,parse_dates=["namedt","nameendt"])
    d=d.merge(n,left_on="sym",right_on="ticker"); d=d[(d.date>=d.namedt)&(d.date<=d.nameendt)].drop(columns=["namedt","nameendt","ticker","sym"]).drop_duplicates(["date","permno"],keep=False).merge(m,on=['date','permno']); d[C]=d[C].astype('float32'); d.to_parquet(f); print(y,len(d),len(m),flush=True)
