"""Does naming the stocks make the ten-minute query faster? Same day, same numbers expected."""
import sys, time; sys.path.insert(0, 'scratch')
from q import *; import numpy as np
k = '20120613'; cu = con(); c = cu.cursor(); c.execute("set columnar.qual_pushdown_correlation_threshold = 0; set work_mem='512MB'")
NM = pd.read_parquet('scratch/names.parquet'); day = pd.Timestamp(k); o = pd.read_parquet('data/v2/raw/engine/open_2012.parquet'); x = o[(o.date == o.date[o.date < day].max()) & (o.dv > 2e6) & (o.prc >= 4)]; m = NM[(NM.namedt <= day) & (NM.nameendt >= day)]; L = sorted(set(m[m.permno.isin(x.permno)].ticker.dropna())); print(len(L), 'names')
def q(f): return f"""select sym_root sym, floor(date_part('epoch',time_m)/600)::int-57 b, count(*)::int n, sum(price::float8) p, sum(size::float8) v from taqm_2012.ctm_{k} where time_m>='09:30:00' and time_m<'16:00:00' and sym_suffix is null and tr_corr='00' and price>0 and size>=100 and (size<5000 or coalesce(tr_scond,'') !~ '[BGHLMNOPQRTUVWZ4567]') {f} group by 1,2"""
F = {'all': '', 'any': "and sym_root = any(array[" + ",".join("'" + s + "'" for s in L) + "])", 'values': "and sym_root in (select unnest(array[" + ",".join("'" + s + "'" for s in L) + "]))"}; R = {}
for n in ('all', 'any', 'values'): t = time.time(); R[n] = pd.read_sql(q(F[n]), cu); print(n, len(R[n]), round(time.time() - t, 1), flush=True)
a = R['all'][R['all'].sym.isin(L)].sort_values(['sym', 'b']).reset_index(drop=True); b = R['any'].sort_values(['sym', 'b']).reset_index(drop=True); print('same', len(a) == len(b) and bool(np.allclose(a[['n', 'p', 'v']], b[['n', 'p', 'v']])))
