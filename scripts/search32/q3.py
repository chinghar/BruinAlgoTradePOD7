"""Shapes of the additive law in both halves."""
from q1 import *
St = dict(objective="l2", learning_rate=.1, num_leaves=2, min_data_in_leaf=3000, feature_fraction=.6, bagging_fraction=.3, bagging_freq=1, lambda_l2=50, num_threads=6, verbose=-1, max_bin=127); five = ["b", "af10", "last", "nx", "ad", "n", "quake", "size"]
def shapes(k):
    m = lgb.train({**St, "seed": 0}, lgb.Dataset(Z.loc[k, five], Z.yd[k]), 600); med = Z.loc[k, five].median(); o = {}
    for c, g in dict(b=[-.6, -.4, -.3, -.2, -.1, 0, .1, .2, .3, .4, .6], af10=[0, .1, .25, .5, .75, 1, 1.5, 2, 2.3], last=[0, 2, 5, 10, 20, 40, 80, 150, 249, 250], nx=[1, 4, 7, 10, 14, 18, 22, 26, 30, 35, 45, 60, 75, 90, 120], ad=[-.5, -.3, -.2, -.1, -.05, 0, .05, .1, .2, .3, .5], n=[8, 10, 12, 15, 18, 20, 22], quake=[1, 1.5, 2, 2.5, 3, 4, 5, 6], size=[12, 13, 14, 15, 16, 17, 18]).items():
        X = pd.DataFrame([med] * len(g)).reset_index(drop=True); X[c] = g; p = m.predict(X); o[c] = pd.Series(p - p.mean(), g)
    return o
a, b = shapes(E), shapes(L)
for c in a: print(c); print(pd.DataFrame({"98-05": a[c], "06-12": b[c]}).round(3).T.to_string())
