"""Daily close, volume and adjustment factors of all reasonably traded shares in one Asian market, per year, to data/v2/raw/echo."""
import sys,io,time; sys.path.insert(0,'scratch')
from q import *; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
R=Path('data/v2/raw/echo'); M={"JPN":("JPY",5e7),"KOR":("KRW",5e8),"TWN":("TWD",1.5e7),"CHN":("CNY",5e6),"HKG":("HKD",4e6),"THA":("THB",1.5e7),"MYS":("MYR",1.5e6)}
def one(a):
    loc,y=a; f=R/f"{loc}_{y}.parquet"; t=time.time()
    if f.exists(): return loc,y,'have'
    cur,fl=M[loc]; w=f"tpci='0' and curcdd='{cur}' and datadate between '{y}-01-01' and '{y}-12-31' and prccd>0 and loc='{loc}' and fic='{loc}'"; c=con(); b=io.StringIO()
    with c.cursor() as k: k.copy_expert(f"""copy (select gvkey,iid,datadate date,prcod::real o,prccd::real p,prchd::real hi,prcld::real lo,ajexdi::float8 aj,trfd::float8 tr,cshtrd::float8 v,cshoc::float8 sho,exchg from comp_global_daily.g_secd where {w} and gvkey||iid in (select gvkey||iid from comp_global_daily.g_secd where {w} and prccd*cshtrd>{fl} group by 1 having count(*)>=20)) to stdout with csv header""",b)
    c.close(); b.seek(0); d=pd.read_csv(b,dtype={"gvkey":str,"iid":str},parse_dates=["date"]); d.to_parquet(f); return loc,y,len(d),d.gvkey.nunique(),round(time.time()-t)
if __name__=="__main__":
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(one,[(l,y) for l in sys.argv[3:] for y in range(int(sys.argv[1]),int(sys.argv[2])+1)]): print(*r,flush=True)
