"""Single features and boosted trees against the hedged straddle return; costed books on 2006-2012 (trees taught on 1998-2005)."""
import sys, pathlib; sys.path.insert(0, "src"); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore"); import lightgbm as lgb
H = pathlib.Path(__file__).parent; Z = pd.read_parquet(H / "strad_feat.parquet"); Z["yc"] = Z.y.clip(-1, 2); Z["yd"] = Z.yc - Z.groupby("t").yc.transform("mean"); F = [c for c in Z if c not in ("t", "entry", "permno", "act", "y", "sc", "margin", "yc", "yd")]; Z["yr"] = Z.t.dt.year
sh = lambda x: x.mean() / x.std() * 12 ** .5
def ic(f, z): a = z.assign(f=f).groupby("t").apply(lambda q: q.f.rank().corr(q.y.rank())); return a.mean(), a.mean() / a.std() * len(a) ** .5
if __name__ == "__main__":
    print("rank skill of single features, 1998-2005 and 2006-2012"); rows = []
    for c in F: a, b = ic(Z[c], Z[Z.yr <= 2005])if 0 else ic(Z[Z.yr <= 2005][c], Z[Z.yr <= 2005]), ic(Z[Z.yr > 2005][c], Z[Z.yr > 2005]); rows.append((c, *a, *b))
    print(pd.DataFrame(rows, columns=["f", "ic1", "t1", "ic2", "t2"]).set_index("f").round(3).sort_values("t2").to_string())
def book(z, f, frac=.5, hb=1.0, cap=.03, k=1.0):
    """Weights: forecast beyond its own cost; $1 long and $1 short premium; capital = premium + 20% of short stock value."""
    o = []
    for t, q in z.assign(f=f).groupby("t"):
        c = frac * q.hs + hb * q.sc; g = q.f - q.f.mean(); w = np.sign(g) * (g.abs() - k * c).clip(lower=0); L, S_ = w.clip(lower=0), -w.clip(upper=0)
        if (L > 0).sum() < 5 or (S_ > 0).sum() < 5: o.append((q.entry.iloc[0], 0, 0, 0, 0)); continue
        for _ in range(20): L = (L / L.sum()).clip(upper=max(cap, 1 / (L > 0).sum())); S_ = (S_ / S_.sum()).clip(upper=max(cap, 1 / (S_ > 0).sum()))
        L, S_ = L / L.sum(), S_ / S_.sum(); K = 1 + (S_ * q.margin * .2 / .2).sum(); gr = ((L - S_) * q.y).sum() / K; co = ((L + S_) * c).sum() / K; o.append((q.entry.iloc[0], gr, gr - co, (L > 0).sum() + (S_ > 0).sum(), co))
    return pd.DataFrame(o, columns=["d", "gross", "net", "n", "cost"]).set_index("d")
if __name__ == "__main__":
    tr, te = Z[Z.yr <= 2005], Z[Z.yr > 2005]; P = dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=800, feature_fraction=.3, bagging_fraction=.6, bagging_freq=1, lambda_l2=20, num_threads=6, verbose=-1, seed=1)
    own = ["liv", "rest", "inertia", "v5", "v21", "v63", "v252", "size", "hs", "med", "mrv", "div"]; phys = ["d21", "d63", "d252", "bud252", "bud63", "exp", "dist", "quake"]; shock = ["mx5", "mx21", "mx63", "last", "kurt", "mom21", "mom252"]; peer = ["peer", "p_v5", "p_v21", "p_d252", "p_bud252", "p_mx21", "p_exp", "p_div", "p_liv"]
    for lab, cols in {"v252 only": ["v252"], "own volatility": own, "own + heat and quakes": own + phys, "own + shocks": own + shock, "own + peers": own + peer, "all": own + phys + shock + peer}.items():
        pr = np.mean([lgb.train({**P, "seed": s}, lgb.Dataset(tr[cols], tr.yd), 300).predict(te[cols]) for s in range(3)], 0); a = ic(pr, te); res = []
        for frac, hb in ((0, 0), (.5, 1), (.5, .4), (1, 1)): o = book(te, pr, frac, hb); res.append(f"cost {frac}/{hb}: gross {sh(o.gross):.2f} net {sh(o.net):.2f} ret {o.net.mean() * 12:.3f} n {o.n.mean():.0f}")
        print(f"{lab:24s} IC {a[0]:.3f} t {a[1]:.1f} | " + " | ".join(res), flush=True)
