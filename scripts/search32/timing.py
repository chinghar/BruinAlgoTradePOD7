import sys,time; sys.path.insert(0,'scratch')
from q import *; from concurrent.futures import ThreadPoolExecutor
F="sym_suffix is null and tr_corr='00' and price>0 and size>0"
def simple(k): return f"select sym_root s, count(*)::int n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) pv from taqm_{k[:4]}.ctm_{k} where time_m>='09:30:00' and time_m<'15:45:00' and {F} group by 1"
def one(k):
    c=con(); cu=c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); t=time.time(); d=pd.read_sql(simple(k),c); a=time.time()-t; c.close(); return k,len(d),int(d.n.sum()/1e3),round(a,1)
t=time.time()
with ThreadPoolExecutor(5) as ex:
    for r in ex.map(one,['20060614','20100614','20120614','20160614','20200616']): print(*r,flush=True)
print('five at once',round(time.time()-t,1))
c=con(); print(q("select * from taqm_2012.wct_20120614 limit 1",c).T.to_string()); print(pd.read_sql("explain "+simple('20120614'),c).to_string())
