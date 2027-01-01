"""Lock-in detection on the tape. Price push across the minute mark (two seconds before against two seconds after) and across three control marks (13, 30, 47 seconds), summed over 9:45-15:40.
Usage: lock.py y0 y1 workers | lock.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/lock'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""with z as (select sym_root s, price::float8 p, size::float8 v, extract(epoch from time_m)::float8 + 2 e from taqm_{k[:4]}.ctm_{k}
 where time_m>='09:44:58' and time_m<'15:40:00' and sym_suffix is null and tr_corr='00' and price>0 and size>0 and size<5000 and sym_root in (select sym_root from taqm_{k[:4]}.wrds_iid_{k[:4]} where date='{k}' and total_dollar_m>2e7 and sym_suffix is null)),
y as (select s, p, v, floor(e/60)::int m, e-60*floor(e/60) q from z),
x as (select s, p, p*v d, m, q, case when q<4 then 0 when q>=13 and q<17 then 13 when q>=30 and q<34 then 30 when q>=47 and q<51 then 47 end o from y where q<4 or (q>=13 and q<17) or (q>=30 and q<34) or (q>=47 and q<51)),
w as (select s, m, o, avg(p) filter (where q<o+2) p0, avg(p) filter (where q>=o+2) p1, coalesce(sum(d) filter (where q<o+2),0) v0, coalesce(sum(d) filter (where q>=o+2),0) v1, count(*) filter (where q<o+2) n0, count(*) filter (where q>=o+2) n1 from x group by 1,2,3)
select s sym, o, count(*) filter (where n0>0 and n1>0)::int nm, sum(ln(p1/p0))::real r, sum(ln(p1/p0)^2)::real r2, sum(sign(p1-p0)*v1)::real sv, sum(v1)::real v1, sum(v0)::real v0, sum(n1)::int n1, sum(n0)::int n0 from w group by 1,2"""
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
            err=str(e)[:150].replace('\n',' ')
            if 'does not exist' in err and 'relation' in err: return k,'NOTABLE'
            try: loc.c.close()
            except Exception: pass
            time.sleep(6*(a+1))
    return k,'ERR',err
if __name__=='__main__':
    if sys.argv[1]=='time':
        for k in sys.argv[2:] or ('20080611','20120613'):
            print(*one(k),flush=True); d=pd.read_parquet(R/f'{k}.parquet'); g=d.groupby('o')[['nm','v1','v0','n1','n0']].sum(); g['after/before $']=g.v1/g.v0; g['after/before trades']=g.n1/g.n0; print(g.round(3).to_string()); p=d.pivot(index='sym',columns='o',values='r'); print((p.std()*1e4).round(1).to_dict(), p.corr().round(2).to_string())
        sys.exit()
    y0,y1,w=(int(z) for z in sys.argv[1:4]); J=[]
    for y in range(y1,y0-1,-1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
