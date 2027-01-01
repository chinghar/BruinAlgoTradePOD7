"""Two clocks of the tape: trades, mean price, shares and share-weighted price of every stock in ten-minute blocks (0 = 9:30-9:40 ... 36 = 15:30-15:40, 37-38 = 15:40-16:00). Round lots and larger, large special prints left out, stocks with more than $1.5M that day. Usage: sound.py y0 y1 workers stride | sound.py time day [day ...]"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/sound'); R.mkdir(exist_ok=True); loc=threading.local()
SD='scratch'; UN={}
def names(k):
    y=int(k[:4]); f='uni_2004_2012' if y<2013 else ('uni_2013_2024' if y<2025 else 'uni_2025_2026')
    if f not in UN: u=pd.read_parquet(f'{SD}/{f}.parquet'); UN[f]={d.strftime('%Y%m%d'):sorted(g) for d,g in u.groupby('date').ticker}
    return UN[f][k]
def sql(k): L=",".join("'"+x.replace("'","''")+"'" for x in names(k)); return f"""select sym_root sym, floor(date_part('epoch',time_m)/600)::int-57 b, count(*)::int n, avg(price::float8)::real p, sum(size::float8)::real v, (sum(price::float8*size)/sum(size::float8))::real vw from taqm_{k[:4]}.ctm_{k}
where time_m>='09:30:00' and time_m<'16:00:00' and sym_suffix is null and tr_corr='00' and price>0 and size>=100 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]') and sym_root = any(array[{L}]) group by 1,2"""
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0; set work_mem='512MB'"); cu.close()
    return loc.c
def one(k):
    f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time(); err=''
    for a in range(6):
        try: d=pd.read_sql(sql(k),conn()); d=d.astype({'b':'int8','n':'int32','p':'float32','v':'float32','vw':'float32'}).sort_values(['sym','b']); d.to_parquet(f,index=False,compression='zstd'); return k,len(d),round(time.time()-t,1)
        except Exception as e:
            err=str(e)[:160].replace('\n',' ')
            if 'does not exist' in err and 'relation' in err: return k,'NOTABLE'
            try: loc.c.close()
            except Exception: pass
            time.sleep(8*(a+1))
    return k,'ERR',err
if __name__=='__main__':
    if sys.argv[1]=='time':
        for k in sys.argv[2:]: print(*one(k),(R/f'{k}.parquet').stat().st_size//1000,'kB',flush=True); d=pd.read_parquet(R/f'{k}.parquet'); print(d.sym.nunique(),'stocks',d.b.min(),d.b.max()); print(d[d.sym=='IBM'].head(4).to_string())
        sys.exit()
    if sys.argv[1]=='list': J=open(sys.argv[2]).read().split(); w,st,y0,y1=int(sys.argv[3]),1,1,0
    else: y0,y1,w,st=(int(z) for z in sys.argv[1:5]); J=[]
    for y in range(y0,y1+1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    J=[x for a in range(st) for x in J[a::st]]; print(len(J),'days',flush=True); t=time.time()
    J=[x for x in J if not (R/f"{x}.parquet").exists()]; names(J[0]) if J else 0; print(len(J),"to pull",flush=True)
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%50==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
