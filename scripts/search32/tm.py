"""Timing only: how long does the simple 15:40 query take in later years? Prints rows and seconds, keeps nothing."""
import sys,time; sys.path.insert(0,'scratch')
from q import *; c=con(); cu=c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0")
for k in sys.argv[1:]:
    t=time.time(); cu.execute(f"""select count(*) from (select sym_root s, count(*) n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) w from taqm_{k[:4]}.ctm_{k} where time_m>='09:30:00' and time_m<'15:40:00' and sym_suffix is null and tr_corr='00' and price>0 and size>=100 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]') group by 1 having sum(price::float8*size)>5e6) x"""); print(k,cu.fetchone()[0],'stocks',round(time.time()-t,1),'s',flush=True)
