"""Price centres by trade size up to several times of day, per stock and day. Regular trades only (no auction, average-price, late or contingent prints)."""
import sys,time; sys.path.insert(0,'scratch')
from q import *
W={'n':'1','v':'size','l':'ln(size::float8)','s':'sqrt(size::float8)'}
CL=[(1,99),(100,100),(101,499),(500,1999),(2000,9999),(10000,10**9)]
def sql(k,syms=None,cuts=("15:45:00","16:00:00")):
    f=[]
    for c,t in enumerate(cuts):
        w=f"filter (where time_m<'{t}')" if c<len(cuts)-1 else ""
        f+= [f"count(*) {w}::int n{c}", f"sum(size::float8) {w} v{c}", f"sum(lp) {w} pn{c}", f"sum(lp*size) {w} pv{c}", f"sum(sqrt(size::float8)) {w} s{c}", f"sum(lp*sqrt(size::float8)) {w} ps{c}", f"sum(ln(size::float8)) {w} l{c}", f"sum(lp*ln(size::float8)) {w} pl{c}"]
        for i,(a,b) in enumerate(CL): w2=f"filter (where time_m<'{t}' and size between {a} and {b})"; f+=[f"count(*) {w2}::int n{c}_{i}", f"sum(size::float8) {w2} v{c}_{i}", f"sum(lp) {w2} pn{c}_{i}", f"sum(lp*size) {w2} pv{c}_{i}"]
    sy="" if syms is None else "and sym_root in ("+",".join(f"'{s}'" for s in syms)+")"
    return f"select s, {', '.join(f)} from (select sym_root s, time_m, size, ln(price::float8) lp from taqm_{k[:4]}.ctm_{k} where time_m>='09:30:00' and time_m<'{cuts[-1]}' and sym_suffix is null and tr_corr='00' and price>0 and size>0 and coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]' {sy}) a group by s"
if __name__=='__main__':
    c=con(); cu=c.cursor(); cu.execute("set columnar.qual_pushdown_correlation_threshold = 0")
    cr=pd.read_parquet('data/v2/raw/micro/2010.parquet',columns=['date','permno']); 
    nm=q("select permno, ticker from crsp.dsenames where namedt<='2010-06-14' and nameendt>='2010-06-14'",c); s=nm[nm.permno.isin(cr[cr.date==pd.Timestamp('2010-06-14')].permno)].ticker.dropna().tolist(); print(len(s))
    for lab,sy in (('200 names',s[:200]),('all listed names',s),('no name filter',None)):
        t=time.time(); d=pd.read_sql(sql('20100614',sy),c); print(lab,len(d),round(time.time()-t,1),'s')
    print(d[d.s=='IBM'].T.to_string())
    print(q("select tr_scond, count(*) n, sum(size) v from taqm_2010.ctm_20100614 where sym_root='IBM' group by 1 order by 2 desc",c).to_string())
