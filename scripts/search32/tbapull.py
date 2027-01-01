"""TBA trades to 30-minute windows: interdealer median price and customer flow, by coupon, agency, term and settlement month."""
import sys,time; sys.path.insert(0,'scratch')
from q import *; from concurrent.futures import ThreadPoolExecutor
def one(a):
    y,h=a; c=con(); lo,hi=(f'{y}-01-01',f'{y}-06-30') if h==1 else (f'{y}-07-01',f'{y}-12-31'); t=time.time()
    d=q(f"""select trd_exctn_dt d, cusip_id c, (extract(hour from trd_exctn_tm)*2+floor(extract(minute from trd_exctn_tm)/30))::int w,
      count(*) filter (where cntra_mp_id='D')::int nd, percentile_cont(.5) within group (order by rptd_pr) filter (where cntra_mp_id='D') pd,
      percentile_cont(.25) within group (order by rptd_pr) filter (where cntra_mp_id='D') p25, percentile_cont(.75) within group (order by rptd_pr) filter (where cntra_mp_id='D') p75,
      sum(entrd_vol_qt) filter (where cntra_mp_id='D')/1e6 vd,
      count(*) filter (where cntra_mp_id<>'D')::int nc, percentile_cont(.5) within group (order by rptd_pr) filter (where cntra_mp_id<>'D' and rpt_side_cd='S') pcb, percentile_cont(.5) within group (order by rptd_pr) filter (where cntra_mp_id<>'D' and rpt_side_cd='B') pcs,
      sum(entrd_vol_qt) filter (where cntra_mp_id<>'D' and rpt_side_cd='S')/1e6 cbuy, sum(entrd_vol_qt) filter (where cntra_mp_id<>'D' and rpt_side_cd='B')/1e6 csell, max(stlmnt_dt) sd
      from trace_enhanced.trace_spds_tba_enhanced where trd_exctn_dt between '{lo}' and '{hi}' and trc_st='T' and (asof_cd is null or asof_cd not in ('A','R')) and trd_mod_4 is null and entrd_vol_qt>=1000000 and rptd_pr between 70 and 130
      and substr(cusip_id,1,3) in ('01F','02R','21H','01N') and substr(cusip_id,7,1) in ('6','4') group by 1,2,3""",c)
    d.to_parquet(f'scratch/tba/{y}_{h}.parquet'); c.close(); return y,h,len(d),d.d.nunique(),round(time.time()-t)
ys=[int(x) for x in sys.argv[1:]]
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(one,[(y,h) for y in ys for h in (1,2)]): print(*r,flush=True)
