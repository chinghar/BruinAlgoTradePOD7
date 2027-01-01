"""What sits on the tape outside ordinary trading: dollar volume, size and distance from the day's VWAP by sale condition. A few sample days."""
import sys,time; sys.path.insert(0,'scratch')
from q import *; from concurrent.futures import ThreadPoolExecutor
pd.set_option('display.width',250)
def retry():
    for a in range(12):
        try: return con()
        except Exception as e: time.sleep(10)
    raise SystemExit('no connection')
def one(k):
    c=retry(); cu=c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); t=time.time()
    d=pd.read_sql(f"""with a as (select sym_root s, coalesce(tr_scond,'') c, ex, price::float8 p, size::float8 v, time_m tm from taqm_{k[:4]}.ctm_{k} where sym_suffix is null and tr_corr='00' and price>0 and size>0),
    w as (select s, sum(p*v)/sum(v) vw, sum(p*v) tot from a where tm between '09:30:00' and '16:00:00' and v<5000 group by 1 having sum(p*v)>1e7)
    select c, (case when tm<'09:30:00' then 'pre' when tm<'15:40:00' then 'day' when tm<'16:00:30' then 'end' else 'post' end) per, count(*) n, sum(p*v)/1e6 musd, avg(v) size, sum(p*v*abs(ln(p/vw)))/sum(p*v)*1e4 absdev, sum(p*v*ln(p/vw))/sum(p*v)*1e4 dev, avg((ex='D')::int) offex
    from a join w using (s) group by 1,2""",c); c.close(); return k,d,round(time.time()-t)
if __name__=='__main__':
    K=sys.argv[1:] or ['20050615','20070613','20090610','20110615','20120613']
    with ThreadPoolExecutor(4) as ex:
        for k,d,t in ex.map(one,K):
            d['share']=d.musd/d.musd.sum(); print(k,t,'s total $bn',round(d.musd.sum()/1e3,1)); print(d.sort_values('musd',ascending=False).head(26).round(3).to_string(index=False),flush=True); d.to_parquet(f'scratch/mix_{k}.parquet')
