"""What is left after the budget, by date of the next earnings (days after entry), by half; implied against realised volatility by the same groups."""
from o2 import *
Z = pd.read_parquet(H / "strad_feat4.parquet"); E, L = Z.yr <= 2005, Z.yr > 2005; dm = lambda c: Z[c] - Z.groupby("t")[c].transform("mean")
for k, b in ((E, .41), (L, .20)): Z.loc[k, "res"] = (Z.yd - b * dm("b_heat"))[k]
Z["res"] -= Z.groupby("t").res.transform("mean"); Z["rvd"] = dm("rv"); Z["nd"] = Z.groupby("t").n_.transform("first") * 7 / 5
Z["rel"] = pd.cut(Z.dist - Z.nd, [-60, -25, -18, -11, -4, 0, 4, 11, 18, 32, 60, 200], labels=["first days", "week 1", "week 2", "week 3", "last days", "0-4 after", "to 11", "to 18", "to 32", "to 60", "none"])
def tab(g, cols=("res", "b_heat", "rvd", "yd")):
    for lab, k in (("98-05", E), ("06-12", L)):
        q = Z[k]; o = {}
        for c in cols: a = q.groupby([g, "t"], observed=True)[c].mean().groupby(g, observed=True); o[c] = a.mean(); o["t " + c] = a.mean() / a.std() * a.count() ** .5
        o["n"] = q.groupby(g, observed=True).size() / q.t.nunique(); print(lab); print(pd.DataFrame(o).round(3).T.to_string())
tab("rel", ("res", "yd")); Z["afg"] = pd.cut(Z.af10, [-1, 1e-6, .25, .5, 1, 1.5, 4]); tab("afg", ("res", "yd")); Z["sg"] = pd.cut(Z["ad"], [-.51, -.25, -.12, -.05, 0, .05, .12, .25, .51]); tab("sg", ("res", "yd"))
Z["hg"] = pd.cut(Z["hs"], [0, .02, .035, .05, .075, .13]); Z["s5"] = np.ceil(Z.groupby("t").b_heat.rank(pct=True) * 5); print(Z.groupby([Z.yr > 2005, "hg", "s5"], observed=True).yd.mean().unstack().round(3).to_string())
