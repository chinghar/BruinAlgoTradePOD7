"""N3: commutator of consecutive 63-day network correlation matrices gates within-network 5-day reversal.

kappa = ||[Ca, Cb]||_F / (||Ca-I||_F ||Cb-I||_F); delta = ||Ca - Cb||_F / ||Cb - I||_F (standard change stat, N0 gate).
Null for kappa: 200 Gaussian draws of two 63-day windows from the 252-day formation correlation."""
import json

import numpy as np
import pandas as pd

from netspec.edge import bt
from netspec.novel import evalx, nets, prep

d = prep.load()
E, R, F = d["E"], d["Ru"], d["F"]
N = nets.load()
dates = E.index
Ev = E.fillna(0.0)
X5 = Ev.rolling(5).sum()
rng = np.random.default_rng(11)
colpos = {c: i for i, c in enumerate(E.columns)}


def corr(X):
    X = X - X.mean(-2, keepdims=True)
    S = np.swapaxes(X, -1, -2) @ X
    s = np.sqrt(np.diagonal(S, axis1=-2, axis2=-1))
    return S / s[..., :, None] / s[..., None, :]


def kap(Ca, Cb):
    I = np.eye(Ca.shape[-1])
    Xa, Xb = Ca - I, Cb - I
    c = Xa @ Xb - Xb @ Xa
    return np.linalg.norm(c, axis=(-2, -1)) / np.linalg.norm(Xa, axis=(-2, -1)) / np.linalg.norm(Xb, axis=(-2, -1))


recs = []
for m in sorted(N):
    pos = dates.get_loc(m)
    nxt = np.where((dates > m) & (dates.to_period("M") == (m + pd.offsets.MonthEnd(1)).to_period("M")))[0]
    if len(nxt) == 0:
        continue
    for g, mc in N[m]:
        g = list(g)
        A = Ev.iloc[pos - 62:pos + 1][g].values
        B = Ev.iloc[pos - 125:pos - 62][g].values
        Ca, Cb = corr(A), corr(B)
        k = float(kap(Ca, Cb))
        dl = float(np.linalg.norm(Ca - Cb) / np.linalg.norm(Cb - np.eye(len(g))))
        C0 = corr(Ev.iloc[pos - 251:pos + 1][g].values)
        L = np.linalg.cholesky(C0 + 1e-9 * np.eye(len(g)))
        Z = rng.standard_normal((200, 2, 63, len(g))) @ L.T
        nk = kap(corr(Z[:, 0]), corr(Z[:, 1]))
        recs.append(dict(m=m, g=g, nxt=nxt, kappa=k, delta=dl, kq=float((nk < k).mean()),
                         str_change=float(np.linalg.norm(Ca - np.eye(len(g))) / np.linalg.norm(Cb - np.eye(len(g))))))
df = pd.DataFrame(recs)
df["k_t"] = df.groupby("m")["kappa"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
df["d_t"] = df.groupby("m")["delta"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
diag = dict(n=len(df), frac_kappa_above_null95=float((df.kq >= 0.95).mean()), kappa_mean=float(df.kappa.mean()),
            corr_kappa_delta=float(df[["kappa", "delta"]].corr().iloc[0, 1]))
print("diag", diag)


def book(sel, sign=1.0):
    W = np.zeros((len(dates), len(E.columns)))
    for _, r in df[sel].iterrows():
        x = X5.iloc[r.nxt][r.g].values
        fc = -sign * (x - x.mean(1, keepdims=True))
        sc = np.abs(fc).sum(1, keepdims=True)
        fc = np.divide(fc, sc, out=np.zeros_like(fc), where=sc > 0)
        W[np.ix_(r.nxt, [colpos[c] for c in r.g])] += fc
    return evalx.norm_gross(pd.DataFrame(W, index=dates, columns=E.columns))


out = {}
for lab, sel in [("rev_all", df.kappa >= 0), ("rev_kappa_low", df.k_t == 0), ("rev_kappa_mid", df.k_t == 1),
                 ("rev_kappa_high", df.k_t == 2), ("rev_delta_low", df.d_t == 0), ("rev_delta_high", df.d_t == 2),
                 ("rev_kappa_null_ok", df.kq < 0.95), ("rev_kappa_null_exceed", df.kq >= 0.95)]:
    out[lab] = evalx.summary(book(sel), R, F, lab)
bt.log(dict(id="N3", family="N3 commutator gate", desc="within-network 5d reversal by kappa tercile / null exceedance vs delta tercile",
            n_configs=len(out), diag=diag, results=out))
json.dump(dict(diag=diag, results=out), open("reports_v2/n3_result.json", "w"), indent=1, default=float)
