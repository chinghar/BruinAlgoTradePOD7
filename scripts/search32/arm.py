"""One row per stock and day from every ordinary trade of 100 shares or more, 9:30-16:00. Part before 15:40: trades n, mean price p, shares v, share-weighted price vw, share-weighted gaps ln(mean price / share-weighted price) inside a minute (a1), five minutes (a5) and half-hours (a30), mean of minute prices (tw), last five minutes' mean price (last). Part 15:40-16:00: n2, p2, v2, vw2. Usage: arm.py y0 y1 workers stride | arm.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/arm'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""with t as (select sym_root s, floor(date_part('epoch',time_m)/60)::int m, count(*) n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) w from taqm_{k[:4]}.ctm_{k}
where time_m>='09:30:00' and time_m<'16:00:00' and sym_suffix is null and tr_corr='00' and price>0 and size>=100 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]') group by 1,2),
b as (select s, m/5 f, (m>=940) z, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(v*ln(p/n*v/w)) a1, sum(p/n) tw, count(*) k from t group by 1,2,3),
c as (select s, f/6 h, z, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(a1) a1, sum(v*ln(p/n*v/w)) a5, sum(tw) tw, sum(k) k, max(p/n) filter (where f=187) last from b group by 1,2,3),
d as (select s, z, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(a1) a1, sum(a5) a5, sum(v*ln(p/n*v/w)) a30, sum(tw) tw, sum(k) k, max(last) last from c group by 1,2)
select a.s sym, a.n::int n, (a.p/a.n)::real p, a.v::real v, (a.w/a.v)::real vw, (a.a1/a.v)::real a1, (a.a5/a.v)::real a5, (a.a30/a.v)::real a30, (a.tw/a.k)::real tw, a.k::int k, a.last::real last, e.n::int n2, (e.p/e.n)::real p2, e.v::real v2, (e.w/e.v)::real vw2 from (select * from d where not z) a left join (select * from d where z) e on a.s=e.s where a.w>1.5e6"""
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
        for k in ('20060614','20120613'): print(*one(k),flush=True)
        d=pd.read_parquet(R/'20120613.parquet').set_index('sym'); print(d.loc[['IBM','GE']].T.to_string()); e=pd.read_parquet(R.parent/'scal/20120613.parquet').set_index('sym'); j=d.join(e,rsuffix='_s',how='inner'); print({c: float(j[c].corr(j[c+'_s'])) for c in ('n','v','p','vw','a1','a5','a30')}); sys.exit()
    y0,y1,w,st=(int(z) for z in sys.argv[1:5]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=[x for a in range(st) for x in J[a::st]]; print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
