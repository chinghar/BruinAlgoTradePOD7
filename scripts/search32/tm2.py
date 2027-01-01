"""Timing of query variants on one design day."""
import sys,time; sys.path.insert(0,'scratch')
from q import *; c=con(); cu=c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0; set work_mem='512MB'")
W="where time_m>='09:30:00' and time_m<'15:40:00' and sym_suffix is null and tr_corr='00' and price>0 and size>=100 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]')"
k=sys.argv[1]; T=f"taqm_{k[:4]}.ctm_{k}"
Q={"minute, date_part": f"select count(*), sum(w) from (select sym_root s, floor(date_part('epoch',time_m)/60)::int m, count(*) n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) w from {T} {W} group by 1,2) x",
"minute, extract": f"select count(*), sum(w) from (select sym_root s, (extract(hour from time_m)*60+extract(minute from time_m))::int m, count(*) n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) w from {T} {W} group by 1,2) x",
"symbol only": f"select count(*), sum(w) from (select sym_root s, count(*) n, sum(price::float8) p, sum(size::float8) v, sum(price::float8*size) w from {T} {W} group by 1) x",
"scan only": f"select count(*), sum(price) from {T} {W}"}
for n,s in Q.items(): t=time.time(); cu.execute(s); r=cu.fetchone(); print(k,n,r,round(time.time()-t,1),'s',flush=True)
