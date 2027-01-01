"""A prism for the tape: inside each minute, how far does each kind of trade sit from the minute's mean price? Kinds: exchange code and sweep flag (ISO), off-exchange split by price inside the cent. Trades 9:30-15:40. One row per stock and kind: n trades, v shares, d = sum over trades of (price / minute mean price - 1) in bp, dv = the same weighted by shares. Usage: prism.py y0 y1 workers stride | prism.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/prism'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""with t as (select sym_root s, floor(date_part('epoch',time_m)/60)::int m, ex||(case when position('F' in coalesce(tr_scond,''))>0 then 'F' else '' end) l, count(*) n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) w from taqm_{k[:4]}.ctm_{k}
where time_m>='09:30:00' and time_m<'15:40:00' and sym_suffix is null and tr_corr='00' and price>0 and size>0 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]') group by 1,2,3),
a as (select *, sum(n) over q nn, sum(p) over q pp from t window q as (partition by s,m))
select s sym, l, sum(n)::int n, sum(v)::real v, (1e4*sum(p*nn/pp-n))::real d, (1e4*sum(w*nn/pp-v))::real dv from a group by 1,2"""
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
        for k in ('20120613',): print(*one(k),flush=True); d=pd.read_parquet(R/f'{k}.parquet'); g=d.groupby('l')[['n','v']].sum(); print((g/g.sum()).round(3).sort_values('n',ascending=False).head(24).to_string()); print(d[d.sym=='IBM'].assign(bp=lambda x:x.d/x.n).round(3).to_string())
        sys.exit()
    y0,y1,w,st=(int(z) for z in sys.argv[1:5]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=[x for a in range(st) for x in J[a::st]]; print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
