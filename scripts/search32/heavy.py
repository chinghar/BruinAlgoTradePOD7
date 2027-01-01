"""Individual trades summed by stock, half hour and venue (exchange or off-exchange), so that size-price covariances can be built at any cut. Every `step`-th trading day."""
import sys,time; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor; import threading
R=Path('data/v2/raw/heavy'); M=Path('data/v2/raw/micro'); loc=threading.local()
def one(a):
    d,sy=a; k=pd.Timestamp(d).strftime('%Y%m%d'); f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time()
    for _ in range(3):
        try:
            if not hasattr(loc,'c') or loc.c.closed: loc.c=con()
            x=pd.read_sql(f"""select sym_root s, least((extract(epoch from time_m)/1800)::int - 19 + case when mod((extract(epoch from time_m))::int,1800)>=900 then 0 else 1 end, 13)::int h, (ex='D')::int o, count(*)::int n, sum(size::float8)::real v, sum(price*size)::float8 pv, sum(price)::float8 p, sum(ln(size))::real l, sum(ln(size)*price)::float8 pl,
              count(*) filter (where price*size>=50000)::int n5, sum(price) filter (where price*size>=50000)::float8 p5, sum(size::float8) filter (where price*size>=50000)::real v5, count(*) filter (where price*size>=200000)::int n2, sum(price) filter (where price*size>=200000)::float8 p2, sum(size::float8) filter (where price*size>=200000)::real v2
              from taqm_{k[:4]}.ctm_{k} where sym_suffix is null and tr_corr='00' and time_m between '09:31:00' and '15:59:30' and price>0 and size>0 and coalesce(tr_scond,'') !~ '[BCGHLMNOPQRTUVWZ4567]' and sym_root in ({','.join("'"+z+"'" for z in sy)}) group by 1,2,3""",loc.c); break
        except Exception as e:
            err=str(e)[:80]
            try: loc.c.close()
            except Exception: pass
            time.sleep(3)
    else: return k,'ERR',err
    x.to_parquet(f); return k,len(x),round(time.time()-t)
if __name__=='__main__':
    y0,y1,step,off,w=(int(z) for z in sys.argv[1:6]); J=[]
    c=con(); nm=pd.read_sql("select permno,namedt,nameendt,ticker from crsp.dsenames where ticker is not null and shrcd in (10,11) and exchcd in (1,2,3)",c,parse_dates=['namedt','nameendt']); c.close()
    for y in range(y0,y1+1):
        m=pd.read_parquet(M/f"{y}.parquet",columns=['date','permno']); m=m.merge(nm,on='permno'); m=m[(m.date>=m.namedt)&(m.date<=m.nameendt)]; D=sorted(m.date.unique()); g=m.groupby('date').ticker.unique(); J+=[(d,list(g[d])) for d in D[off::step]]
    print(len(J),'days',flush=True)
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%20==0 or 'ERR' in r: print(i,*r,flush=True)
