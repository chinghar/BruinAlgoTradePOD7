"""Ten-minute bins from 9:30 to 16:00 per stock and day: trades, price and shares summed by count and by shares. Usage: bins.py y0 y1 workers | bins.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; import numpy as np; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/bins'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""select sym, b, n, p::real p, v, pv::real pv from (select sym, b, count(*)::int n, sum(p)/count(*) p, sum(v)::float8 v, sum(p*v)/sum(v) pv, sum(sum(p*v)) over (partition by sym) tot
from (select sym_root sym, price::float8 p, size::float8 v, ((extract(epoch from time_m)::float8-34200)/600)::int2 b from (select sym_root, price, size, time_m - interval '5 minutes' time_m from taqm_{k[:4]}.ctm_{k} where time_m>='09:30:00' and time_m<'16:00:00' and sym_suffix is null and tr_corr='00' and price>0 and size>0
and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]')) y) x group by sym, b) z where tot>8e6"""
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); cu.close()
    return loc.c
def one(k):
    f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time(); err=''
    for a in range(5):
        try: d=pd.read_sql(sql(k),conn()); d['v']=d.v.astype('float32'); d['b']=d.b.astype('int8'); d.to_parquet(f); return k,d.sym.nunique(),len(d),round(time.time()-t,1)
        except Exception as e:
            err=str(e)[:120].replace('\n',' ')
            if 'does not exist' in err and 'relation' in err: return k,'NOTABLE'
            try: loc.c.close()
            except Exception: pass
            time.sleep(5*(a+1))
    return k,'ERR',err
if __name__=='__main__':
    if sys.argv[1]=='time':
        for k in ('20060614','20120614'): print(*one(k),flush=True)
        d=pd.read_parquet(R/'20120614.parquet'); print(d[d.sym=='IBM'].sort_values('b').to_string()); sys.exit()
    y0,y1,w=(int(z) for z in sys.argv[1:4]); J=[]
    for y in range(y1,y0-1,-1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
