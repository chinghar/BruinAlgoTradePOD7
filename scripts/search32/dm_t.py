import sys; sys.path.insert(0,'scratch')
import demon as m, pandas as pd
print(*m.one('20120613')); a=pd.read_parquet(m.R/'20120613.parquet').set_index(['sym','l']); b=pd.read_parquet('scratch/demon_old_20120613.parquet').set_index(['sym','l']); j=a.join(b,rsuffix='_o',how='outer'); print(len(a),len(b),{c: float((j[c]-j[c+'_o']).abs().max()) for c in ('n','ns','zs','nb','zb','nm')})
