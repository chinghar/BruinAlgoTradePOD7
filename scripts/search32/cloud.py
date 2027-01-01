"""Each stock's trade cloud from 9:30 to 15:40: trades, prices and shares summed by count, by shares and by root of shares; blocks of $200,000 and more apart. Usage: cut.py y0 y1 workers"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/cloud'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""select sym, count(*)::int n, sum(p) p, sum(v) v, sum(p*v) pv, sum(r) r, sum(p*r) pr, sum(v) filter (where p*v>=200000) vb, sum(p*v) filter (where p*v>=200000) pvb, count(*) filter (where p*v>=200000)::int nb, sum(p) filter (where time_m>='15:35:00') pl, count(*) filter (where time_m>='15:35:00')::int nl
from (select sym_root sym, price::float8 p, size::float8 v, sqrt(size::float8) r, time_m from taqm_{k[:4]}.ctm_{k} where time_m>='09:30:00' and time_m<'15:40:00' and sym_suffix is null and tr_corr='00' and price>0 and size>0
and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNPRTUVWZ4567]')) x group by 1 having sum(p*v)>5e6"""
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); cu.close()
    return loc.c
def one(k):
    f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time(); err=''
    for a in range(5):
        try: d=pd.read_sql(sql(k),conn()); d.to_parquet(f); return k,len(d),round(time.time()-t,1)
        except Exception as e:
            err=str(e)[:90].replace('\n',' ')
            if 'does not exist' in err: return k,'NOTABLE'
            try: loc.c.close()
            except Exception: pass
            time.sleep(5*(a+1))
    return k,'ERR',err
if __name__=='__main__':
    y0,y1,w=(int(z) for z in sys.argv[1:4]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=J[::2]+J[1::2]; print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
