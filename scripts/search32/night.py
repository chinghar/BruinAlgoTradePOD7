"""Trades outside regular hours and the last quotes before the opening auction, per stock and day, cut at 9:27:00. Usage: night.py first_year last_year workers"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/night'); R.mkdir(exist_ok=True); loc=threading.local()
BAD="coalesce(tr_scond,'') !~ '[BGHLMNPQRVWZ4567]'"                       # averaged, late, out of sequence, derivative and contingent prints
AGG="count(*)::int n, sum(size::float8) v, sum(price*size)::float8 pv, max(array[extract(epoch from time_m)::float8, tr_seqnum::float8, price::float8]) last"
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); cu.close()
    return loc.c
def one(k):
    f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time(); y=k[:4]
    for a in range(4):
        try:
            c=conn(); p=pd.read_sql(f"select sym_root s, {AGG}, sum(price*size) filter (where price*size>=50000)::float8 big, count(*) filter (where time_m>='08:00:00')::int n8 from taqm_{y}.ctm_{k} where time_m>='04:00:00' and time_m<'09:27:00' and sym_suffix is null and tr_corr='00' and price>0 and size>0 and {BAD} group by 1",c)
            h=pd.read_sql(f"select sym_root s, {AGG} from taqm_{y}.ctm_{k} where time_m>='16:01:30' and sym_suffix is null and tr_corr='00' and price>0 and size>0 and {BAD} group by 1",c)
            b=pd.read_sql(f"select sym_root s, (array_agg(best_bid order by time_m desc))[1]::real b, (array_agg(best_ask order by time_m desc))[1]::real a from taqm_{y}.complete_nbbo_{k} where time_m>='09:15:00' and time_m<'09:27:00' and sym_suffix is null and best_bid>0 and best_ask>best_bid group by 1",c); break
        except Exception as e:
            err=str(e)[:90]
            try: loc.c.close()
            except Exception: pass
            time.sleep(4*(a+1))
    else: return k,'ERR',err
    for d in (p,h): d['t_last']=[z[0] for z in d['last']]; d['last']=[z[2] for z in d['last']]
    d=b.merge(p,on='s',how='outer').merge(h.add_suffix('_ah').rename(columns={'s_ah':'s'}),on='s',how='outer'); d.to_parquet(f); return k,len(d),round(time.time()-t,1)
if __name__=='__main__':
    y0,y1,w=(int(z) for z in sys.argv[1:4]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
