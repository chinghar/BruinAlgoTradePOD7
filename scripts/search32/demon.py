"""Maxwell's demon: what wholesalers give back. Off-exchange trades with a price inside the cent, 9:30-16:00, before and after 15:40. Fraction z of a cent: (0,.4) = a public seller improved by z, (.6,1) = a public buyer improved by 1-z, [.4,.6] = midpoint. Usage: demon.py y0 y1 workers stride | demon.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/demon'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""select s sym, l, (case when z<=.00005 or z>=.99995 then 0 when z<.399999 then 1 when z>.600001 then 2 else 3 end)::int c, count(*)::int n, sum(v)::real v, sum(z)::real z, sum(z*v)::real zv
from (select sym_root s, (time_m>='15:40:00')::int l, size::float8 v, price::float8*100-floor(price::float8*100) z from taqm_{k[:4]}.ctm_{k} where ex='D' and time_m>='09:30:00' and time_m<'16:00:00' and sym_suffix is null and tr_corr='00' and price>=1 and size>0) x group by 1,2,3"""
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0; set work_mem='256MB'"); cu.close()
    return loc.c
def one(k):
    f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time(); err=''
    for a in range(6):
        try: d=pd.read_sql(sql(k),conn()); d.to_parquet(f); return k,len(d),round(time.time()-t,1)
        except Exception as e:
            err=str(e)[:160].replace('\n',' ')
            if 'does not exist' in err and 'relation' in err: return k,'NOTABLE'
            try: loc.c.close()
            except Exception: pass
            time.sleep(8*(a+1))
    return k,'ERR',err
if __name__=='__main__':
    if sys.argv[1]=='time':
        for k in ('20080611','20100616','20120613'): print(*one(k),flush=True); d=pd.read_parquet(R/f'{k}.parquet'); d=d[d.l==0].set_index('sym'); print(d.groupby('c')[['n','v']].sum())
        sys.exit()
    y0,y1,w,st=(int(z) for z in sys.argv[1:5]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=[x for a in range(st) for x in J[a::st]]; print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
