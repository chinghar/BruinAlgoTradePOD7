"""Every big print that is not ordinary trading (average-price, derivatively priced, contingent, late, prior-reference), all hours, at least 2,000 shares and $100,000. Usage: dark.py y0 y1 workers | dark.py time"""
import sys,time,threading; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/dark'); R.mkdir(exist_ok=True); loc=threading.local()
def sql(k): return f"""select sym_root sym, (extract(epoch from time_m)::float8)::int sec, price::float8 p, size::int v, rtrim(tr_scond) c, ex from taqm_{k[:4]}.ctm_{k} where size>=2000 and sym_suffix is null and tr_corr='00' and price*size>=100000 and tr_scond ~ '[BWZLGUPV47HCNRKSADJY]' and tr_scond !~ '[OQM56]'"""
def conn():
    if not hasattr(loc,'c') or loc.c.closed: loc.c=con(); cu=loc.c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); cu.close()
    return loc.c
def one(k):
    f=R/f"{k}.parquet"
    if f.exists(): return k,'have'
    t=time.time(); err=''
    for a in range(6):
        try: d=pd.read_sql(sql(k),conn()); d.to_parquet(f); return k,len(d),round(time.time()-t,1)
        except Exception as e:
            err=str(e)[:120].replace('\n',' ')
            if 'does not exist' in err and 'relation' in err: return k,'NOTABLE'
            try: loc.c.close()
            except Exception: pass
            time.sleep(6*(a+1))
    return k,'ERR',err
if __name__=='__main__':
    if sys.argv[1]=='time':
        for k in ('20060614','20090610','20120613'): print(*one(k),flush=True)
        d=pd.read_parquet(R/'20120613.parquet'); print(d.groupby(d.c.str.strip()).agg(n=('v','size'),v=('v','sum')).sort_values('v',ascending=False).head(15)); print(d[d.sym=='IBM'].head(12)); sys.exit()
    y0,y1,w=(int(z) for z in sys.argv[1:4]); J=[]
    for y in range(y1,y0-1,-1): J+=sorted(pd.to_datetime(pd.read_parquet(f'data/v2/raw/crsp_{y}.parquet',columns=['date']).date.unique()).strftime('%Y%m%d'))
    print(len(J),'days',flush=True); t=time.time()
    with ThreadPoolExecutor(w) as ex:
        for i,r in enumerate(ex.map(one,J)):
            if i%100==0 or 'ERR' in r or 'NOTABLE' in r: print(i,*r,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
