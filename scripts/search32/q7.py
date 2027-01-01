"""Walk-forward inside the design years: each January the law is taught again on past cycles only. All past or the last years; few forces or all; books at three cost levels."""
from q1 import *
for c in ("r1", "r21"): Z[c] = pd.read_parquet(H / "hl_1997_2012.parquet", columns=[c])[c].to_numpy()
Z["y"], Z["sc"] = Z.y20, Z.sc20; Z["yc"] = Z.y.clip(-1, 2); Z["yd"] = Z.yc - gm("yc"); P = dict(objective="l2", learning_rate=.05, num_leaves=8, min_data_in_leaf=4000, feature_fraction=.6, bagging_fraction=.3, bagging_freq=1, lambda_l2=50, num_threads=7, verbose=-1, max_bin=63)
SETS = {"five": ["b", "af10", "last", "nx", "ad"], "seven": ["b", "af10", "last", "nx", "ad", "ad12", "size"], "nine": ["b", "af10", "last", "nx", "ad", "ad12", "size", "iv", "r1"], "all": ["b", "gs", "iv", "h5", "h21", "h63", "h252", "s21", "s63", "p_h21", "p_h63", "p_af10", "p_mx5", "af3", "af10", "af40", "aq10", "as10", "last", "mx5", "ad", "ad12", "size", "quake", "nx", "exp", "n", "hs", "r1", "r21"]}
ty = pd.DatetimeIndex(Z.fri).year.to_numpy()
def refit(y, span): k = (ty < y) & (ty >= y - span) & (Z.exp == 0).to_numpy(); return sm.OLS(Z.rv[k], sm.add_constant(Z.loc[k, HC])).fit()
def walk(F, span, n=250, first=2003, lin=False):
    out = np.full(len(Z), np.nan)
    for y in range(first, 2013):
        k, v = (ty < y) & (ty >= y - span), ty == y; h_ = refit(y, span).predict(sm.add_constant(Z[HC], has_constant="add")); Z["b"] = (.5 * np.log((Z.nq * np.exp(2 * h_) + Z.exp * (Z.quake * np.exp(Z.h252)) ** 2) / Z.n) - Z.iv).astype("float32")
        out[v] = np.mean([lgb.train({**P, "seed": s}, lgb.Dataset(Z.loc[k, F], Z.yd[k]), n).predict(Z.loc[v, F]) for s in range(2)], 0)
    return out
def rows(lab, pr, m=.6, k=1.0): v = np.isfinite(pr); q = Z[v]; o = [book(q, m * pr[v], fr, hb, k=k) for fr, hb in ((.5, 1), (1, 1), (1, 2))]; l = o[0].net[o[0].index.year >= 2008]; print(f"{lab:22s} IC {ic(pr[v], q)[0]:.3f} gross {sh(o[0].gross):.2f} net {sh(o[0].net):.2f} full {sh(o[1].net):.2f} doubled {sh(o[2].net):.2f} | net 2008-12 {sh(l):.2f} n {o[0].n.mean():.0f}", {y: round(x * 100) for y, x in o[0].net.groupby(o[0].index.year).sum().items()}, flush=True)
if __name__ == "__main__":
    K = {}
    for s_, span in (("five", 99), ("seven", 99), ("seven", 5), ("seven", 8), ("nine", 99), ("all", 99), ("all", 6)): K[s_, span] = walk(SETS[s_], span); rows(f"{s_} past {span}", K[s_, span])
    for m in (1, .8, .4): rows(f"seven all x{m}", K["seven", 99], m)
    np.savez(H / "q7.npz", **{f"{a}_{b}": v for (a, b), v in K.items()})
