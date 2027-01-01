"""The arm split by time scale, trades 9:30-15:40: share-weighted gap between the simple mean price and the share-weighted price inside the same minute (a1), then between minutes inside 5 minutes (a5), inside 30 minutes (a30), and between half-hours (rest). Same split for trades of 10,000 shares or more (b*). Usage: scal.py y0 y1 workers stride | scal.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/scal'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""with t as (select sym_root s, (extract(hour from time_m)*60+extract(minute from time_m))::int m, price::float8 p, size::float8 v from taqm_{k[:4]}.ctm_{k}
where time_m>='09:30:00' and time_m<'15:40:00' and sym_suffix is null and tr_corr='00' and price>0 and size>0 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]')),
a as (select s, m, count(*) n, sum(p) p, sum(v) v, sum(p*v) w, sum(v) filter (where v>=10000) bv, sum(p*v) filter (where v>=10000) bw from t group by 1,2),
b as (select s, m/5 f, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(bv) bv, sum(bw) bw, sum(v*ln(p/n*v/w)) a1, sum(bv*ln(p/n*bv/bw)) b1, sum(v*(p/n)) q1 from a group by 1,2),
c as (select s, f/6 h, sum(n) n, sum(p) p, sum(v) v, sum(w) w, sum(bv) bv, sum(bw) bw, sum(a1) a1, sum(b1) b1, sum(v*ln(p/n*v/w)) a5, sum(bv*ln(p/n*bv/bw)) b5 from b group by 1,2)
select s sym, sum(n)::int n, (sum(p)/sum(n))::real p, sum(v)::real v, (sum(w)/sum(v))::real vw, (sum(a1)/sum(v))::real a1, (sum(a5)/sum(v))::real a5, (sum(v*ln(p/n*v/w))/sum(v))::real a30, sum(bv)::real bv, (sum(bw)/nullif(sum(bv),0))::real bvw, (sum(b1)/sum(v))::real b1, (sum(b5)/sum(v))::real b5, (sum(bv*ln(p/n*bv/bw))/sum(v))::real b30,
max(p/n) filter (where h=31)::real last, max(p/n) filter (where h=19)::real first from c group by 1 having sum(w)>5e6"""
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
        d=pd.read_parquet(R/'20120613.parquet').set_index('sym'); print(d.loc[['IBM','MSFT','GE','XOM']].T.to_string()); d['D']=pd.Series(__import__('numpy').log(d.p/d.vw)); d=d[d.v*d.vw>2e7]; print((d[['D','a1','a5','a30','b1','b5','b30']].std()*1e4).round(2).to_dict()); print(d[['D','a1','a5','a30']].corr().round(2).to_string()); sys.exit()
    y0,y1,w,st=(int(z) for z in sys.argv[1:5]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=[x for a in range(st) for x in J[a::st]]; print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
