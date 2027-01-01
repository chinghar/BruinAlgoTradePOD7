import sys,time; sys.path.insert(0,'scratch')
from q import *; from concurrent.futures import ThreadPoolExecutor
def one(y):
    c=con(); d=q(f"""select o.secid,o.date,o.strike_price/1000 k,sum(case when o.cp_flag='C' then o.open_interest else 0 end)::real oic,sum(case when o.cp_flag='P' then o.open_interest else 0 end)::real oip,avg(o.impl_volatility)::real iv,max(s.close)::real px
     from optionm_all.opprcd{y} o join optionm_all.secprd{y} s on s.secid=o.secid and s.date=o.date where o.exdate between o.date+1 and o.date+2 and extract(dow from o.date)=4 and o.open_interest>0 and abs(o.strike_price/1000/abs(s.close)-1)<.15 group by 1,2,3""",c)
    d.to_parquet(f'scratch/pin/{y}.parquet'); c.close(); return y,len(d),d.date.nunique()
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(one,range(1997,2013)): print(*r,flush=True)
l=q("select secid,permno,sdate,edate,score from wrdsapps_link_crsp_optionm.opcrsphist"); l.to_parquet('scratch/pin/link.parquet'); print(len(l))
