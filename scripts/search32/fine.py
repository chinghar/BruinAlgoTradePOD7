"""The arm split by time scale down to the second, trades 9:30-15:40, 100 shares or more. Nested gaps ln(simple mean price / share-weighted price), share-weighted: inside a second (g0), 1-10 s (g1), 10-60 s (g2), 1-5 min (g3), 5-30 min (g4), over 30 min (g5). They add up to the whole arm up to a Jensen term. Also the last 10 minutes' mean price, first half-hour's mean price and the whole sums. Usage: fine.py y0 y1 workers stride | fine.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/fine'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""with t as (select sym_root s, extract(epoch from time_m)::int x, count(*) n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) w from taqm_{k[:4]}.ctm_{k}
where time_m>='09:30:00' and time_m<'15:40:00' and sym_suffix is null and tr_corr='00' and price>0 and size>=100 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]') group by 1,2),
a as (select s, x/10 x, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(v*ln(p/n*v/w)) g0 from t group by 1,2),
b as (select s, x/6 x, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(g0) g0, sum(v*ln(p/n*v/w)) g1 from a group by 1,2),
c as (select s, x/5 x, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(g0) g0, sum(g1) g1, sum(v*ln(p/n*v/w)) g2 from b group by 1,2),
d as (select s, x/6 x, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(g0) g0, sum(g1) g1, sum(g2) g2, sum(v*ln(p/n*v/w)) g3 from c group by 1,2)
select s sym, sum(n)::int n, (sum(p)/sum(n))::real p, sum(v)::real v, (sum(w)/sum(v))::real vw, (sum(g0)/sum(v))::real g0, (sum(g1)/sum(v))::real g1, (sum(g2)/sum(v))::real g2, (sum(g3)/sum(v))::real g3, (sum(v*ln(p/n*v/w))/sum(v))::real g4, max(p/n) filter (where x=31)::real last, max(p/n) filter (where x=19)::real first from d group by 1 having sum(w)>5e6"""
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0; set work_mem='512MB'"); cu.close()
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
        import numpy as np
        for k in ('20060614','20120613'):
            print(*one(k),flush=True); d=pd.read_parquet(R/f'{k}.parquet').set_index('sym'); d['D']=np.log(d.p/d.vw); d['g5']=d.D-d[['g0','g1','g2','g3','g4']].sum(axis=1); d=d[d.v*d.vw>2e7]; g=['D','g0','g1','g2','g3','g4','g5']; print('std bp',(d[g].std()*1e4).round(2).to_dict()); print('mean bp',(d[g].mean()*1e4).round(2).to_dict()); print(d[g].corr().round(2).to_string())
        sys.exit()
    y0,y1,w,st=(int(z) for z in sys.argv[1:5]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=[x for a in range(st) for x in J[a::st]]; print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
