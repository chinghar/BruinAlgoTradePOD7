"""Mass spectrum of the tape: for each stock and day, trades sorted by size class (shares) and time block: count, shares, mean price, share-weighted price. Usage: spec.py y0 y1 workers stride | spec.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/spec'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""select sym, c, b, count(*)::int n, sum(s)::real v, avg(p)::real p, (sum(p*s)/sum(s))::real vw from (select sym_root sym, price::float8 p, size::float8 s,
case when size<100 then 0 when size<200 then 1 when size<400 then 2 when size<1000 then 3 when size<2000 then 4 when size<5000 then 5 when size<10000 then 6 else 7 end c,
case when time_m<'11:00:00' then 0 when time_m<'13:00:00' then 1 when time_m<'15:00:00' then 2 when time_m<'15:30:00' then 3 when time_m<'15:40:00' then 4 else 5 end b
from taqm_{k[:4]}.ctm_{k} where time_m>='09:30:00' and time_m<'16:00:00' and sym_suffix is null and tr_corr='00' and price>0 and size>0 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]')) x group by 1,2,3"""
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); cu.close()
    return loc.c
def one(k):
    f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time(); err=''
    for a in range(6):
        try:
            d=pd.read_sql(sql(k),conn()); usd=(d.v*d.vw).groupby(d.sym).transform('sum'); d=d[usd>8e6].astype({'c':'int8','b':'int8'}).astype({x:'float32' for x in ('v','p','vw')}); d['sym']=d.sym.astype('category'); d.to_parquet(f,compression='zstd'); return k,d.sym.nunique(),len(d),round(time.time()-t,1)
        except Exception as e:
            err=str(e)[:120].replace('\n',' ')
            if 'does not exist' in err and 'relation' in err: return k,'NOTABLE'
            try: loc.c.close()
            except Exception: pass
            time.sleep(8*(a+1))
    return k,'ERR',err
if __name__=='__main__':
    if sys.argv[1]=='time':
        for k in ('20060614','20120613'): print(*one(k),flush=True)
        d=pd.read_parquet(R/'20120613.parquet'); print(d[d.sym=='IBM'].groupby('c').agg(n=('n','sum'),v=('v','sum'),p=('p','mean')).round(2).T.to_string()); g=d.groupby('c')[['n','v']].sum(); print((g/g.sum()).round(3).T.to_string()); sys.exit()
    y0,y1,w,st=(int(z) for z in sys.argv[1:5]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=[x for a in range(st) for x in J[a::st]]; print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
