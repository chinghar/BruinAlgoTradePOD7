"""Joint cross-section regressions of the hedged straddle return (rank-scaled features), by half; what shocks do once heat and quakes are budgeted; time since the last shock."""
from o2 import *
rk = lambda c: Z.groupby("t")[c].rank(pct=True).fillna(.5) - .5
def fm(cols, z, X):
    B = []
    for t, q in z.groupby("t"): A = np.column_stack([np.ones(len(q)), X.loc[q.index, cols]]); B.append(np.linalg.lstsq(A, q.yc, rcond=None)[0][1:])
    B = np.array(B); return B.mean(0), B.mean(0) / B.std(0) * len(B) ** .5
cols = ["bud63", "d252", "v252", "v21", "liv", "rest", "inertia", "peer", "kurt", "mx63", "last", "quake", "exp", "size", "hs", "mom21", "p_v5", "p_mx21"]; X = pd.DataFrame({c: rk(c) for c in cols}); E, L = Z.yr <= 2005, Z.yr > 2005
for S_ in (cols, ["bud63", "d252", "liv", "peer", "kurt", "last", "quake", "size", "hs"]): a, b = fm(S_, Z[E], X), fm(S_, Z[L], X); print(pd.DataFrame({"98-05": a[0], "t": a[1], "06-12": b[0], "t ": b[1]}, index=S_).round(3).to_string()); print()
Z["g"] = pd.cut(Z["last"], [-1, 2, 5, 10, 21, 42, 63, 126, 249, 251], labels=["0-2", "3-5", "6-10", "11-21", "22-42", "43-63", "64-126", "127-249", "none 250"]); Z["real"] = np.log1p(Z.y.clip(-.99)); 
for lab, k in (("98-05", E), ("06-12", L)): q = Z[k]; a = q.groupby(["g", "t"], observed=True).yd.mean().groupby("g", observed=True); print(lab, "straddle return against the average, by days since the last 4-sd day:", (pd.DataFrame({"ret": a.mean(), "t": a.mean() / a.std() * a.count() ** .5, "n": q.groupby("g", observed=True).size() / q.t.nunique()})).round(3).T.to_string())
