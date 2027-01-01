"""The budget scaled to expected return by one slope (taught 1998-2005); books on 2006-2012 and by year; squares against usual days; what is left for shocks and peers."""
from o2 import *
import statsmodels.api as sm
Z = pd.read_parquet(H / "strad_feat3.parquet"); E, L = Z.yr <= 2005, Z.yr > 2005; T_ = Z.n_ / 252; dm = lambda c: Z[c] - Z.groupby("t")[c].transform("mean")
def fc(c, k=E): b = Z[k & (Z.exp == 0) & np.isfinite(Z.rv)].dropna(subset=c); f = sm.OLS(b.rv + b.liv, sm.add_constant(b[c])).fit(); return f.predict(sm.add_constant(Z[c], has_constant="add"))
def budget(h, hq): return .5 * np.log((Z.nq * np.exp(2 * h) / 252 + Z.exp * (Z.quake * np.exp(hq)) ** 2 / 252) / T_) - Z.liv
Z["b_heat"] = budget(fc(["h21", "h63", "h252", "ph21", "ph63"]), Z.h252); Z["b_own"] = budget(fc(["h21", "h63", "h252"]), Z.h252); Z["b_sq"] = budget(fc(["s21", "s63", "s252"]), Z.s252); Z["b_gs"] = Z.v252
yrs = lambda o: o.net.groupby(o.index.year).apply(lambda q: round(q.sum() * 100)).to_dict()
def slope(c, k=E): x = dm(c)[k]; return (x * Z.yd[k]).sum() / (x ** 2).sum()
if __name__ == "__main__":
    for c in ("b_gs", "b_sq", "b_own", "b_heat"):
        sl = slope(c); a = ic(Z[L][c], Z[L]); res = []
        for m in (1., .6): 
            for fr, hb in ((.5, 1), (.5, .4), (1, 1)): o = book(Z[L], sl * m * Z[c][L], fr, hb); res.append(f"{fr}/{hb} {sh(o.net):.2f} (n {o.n.mean():.0f})")
        o = book(Z[L], sl * .6 * Z[c][L]); print(f"{c:7s} slope 98-05 {sl:.2f} 06-12 {slope(c, L):.2f} IC {a[0]:.3f} (t {a[1]:.1f}) | slope x1: " + " ".join(res[:3]) + " | x.6: " + " ".join(res[3:]), yrs(o), flush=True)
    R = {c: Z.groupby("t")[c].rank(pct=True).fillna(.5) - .5 for c in ("b_heat", "b_sq", "kurt", "mx63", "mx21", "last", "mom21", "peer", "rest", "exp", "quake", "size", "hs", "liv", "inertia", "p_v5")}; X = pd.DataFrame(R)
    def fm(cols, k): B = np.array([np.linalg.lstsq(np.column_stack([np.ones(len(q)), X.loc[q.index, cols]]), q.yc, rcond=None)[0][1:] for t, q in Z[k].groupby("t")]); return B.mean(0), B.mean(0) / B.std(0) * len(B) ** .5
    for cols in (["b_heat", "b_sq"], ["b_heat", "kurt", "last", "mx21", "mom21"], list(R)): a, b = fm(cols, E), fm(cols, L); print(pd.DataFrame({"98-05": a[0], "t": a[1], "06-12": b[0], "t ": b[1]}, index=cols).round(3).T.to_string())
