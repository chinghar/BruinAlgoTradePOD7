import sys,time; sys.path.insert(0,'scratch')
from q import *
F="sym_suffix is null and tr_corr='00' and price>0 and size>0"
base="count(*)::int n, sum(p) p, sum(v) v, sum(p*v) pv"
opt={'base':base,'+sqrt':base+", sum(sqrt(v)) s, sum(p*sqrt(v)) ps",'+dark':base+", count(*) filter (where ex='D')::int nd, sum(p) filter (where ex='D') pd, sum(v) filter (where ex='D') vd, sum(p*v) filter (where ex='D') pvd",
'+blocks':base+", sum(v) filter (where p*v>=200000) vb, sum(p*v) filter (where p*v>=200000) pvb",'+time':base+", sum(h) t, sum(h*v) tv"}
opt['all']=base+opt['+sqrt'][len(base):]+opt['+dark'][len(base):]+opt['+blocks'][len(base):]+opt['+time'][len(base):]
c=con(); cu=c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0"); k='20120614'
for lab,a in opt.items():
    for tab in ((k,) if lab!='all' else (k,'20060614')):
        t=time.time(); d=pd.read_sql(f"select s, {a} from (select sym_root s, price::float8 p, size::float8 v, ex, extract(epoch from time_m)::float8/3600 h from taqm_{tab[:4]}.ctm_{tab} where time_m>='09:30:00' and time_m<'15:45:00' and {F}) x group by 1",c); print(lab,tab,len(d),round(time.time()-t,1),'s',flush=True)
print(d[d.s=='IBM'].T.to_string())
