"""Rebuild against original, day by day. Usage: compare.py [switches]"""
import pickle, sys
import numpy as np, pandas as pd
sw = sorted(sys.argv[1:]); sh = lambda v: v.mean() / v.std() * 252 ** .5; mo = lambda v: (lambda m: m.mean() / m.std() * 12 ** .5)(v.groupby(v.index + pd.offsets.MonthEnd(0)).sum())
for p in ("test", "last"):
    A = {z[0]: z[1]["FULL"] for z in pickle.load(open(f"reports_engine2/{p}_markets.pkl", "rb"))}; Z = {m: pickle.load(open(f"data/v2/raw/engine/rebuild/{'_'.join([p, m, *sw])}.pkl", "rb")) for m in A}; B = {m: z["daily"] for m, z in Z.items()}; A["ALL"], B["ALL"] = (pd.concat(X.values()).groupby(level=0).sum(numeric_only=True) for X in (A, B))
    print(p, sw); print(pd.DataFrame({m: dict(days=len(B[m]), corr=np.corrcoef(A[m].net.reindex(B[m].index), B[m].net)[0, 1], original=sh(A[m].net), rebuild=sh(B[m].net), original_month=mo(A[m].net), rebuild_month=mo(B[m].net), turnover_ratio=B[m].to.mean() / A[m].to.mean(), stopped=len(Z[m]["gone"]) if m in Z else sum(len(z["gone"]) for z in Z.values())) for m in A}).T.round(4).to_string())
