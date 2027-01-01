"""Does creep after index pushes add to the strip's own trend? Next-day hedged return of years 2-4 on both, and by half. Also: trend split into the part explained by past index moves and the rest; and along the strip (does a push travel from near to far years?)."""
import numpy as np, pandas as pd
src = open("scratch/cp1.py").read().split("L = 15")[0]; exec(src)
def ols(y, X, names):
    k = y.notna() & X.notna().all(axis=1); y, A = y[k].to_numpy(), np.c_[np.ones(k.sum()), X[k]]; b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; Q = np.linalg.inv(A.T @ A); u = A * e[:, None]; V = u.T @ u
    for l in range(1, 6): g = u[l:].T @ u[:-l]; V += (1 - l / 6) * (g + g.T)
    se = np.sqrt(np.diag(Q @ V @ Q)); return " ".join(f"{n} {c*1e4:+.1f}bp({c/s:+.1f})" for n, c, s in zip(names, b[1:], se[1:])) + f" n {len(y)}"
be = {y: (D[y].rolling(250, min_periods=120).cov(idx) / idx.rolling(250, min_periods=120).var()).shift(1) for y in D}; H = pd.DataFrame({y: D[y] - be[y] * idx for y in D}); z = lambda a: a / a.std()
w = sum(np.exp(-l / 3) * idx.shift(l) for l in range(15)); own = D[[2, 3, 4]].mean(axis=1); r = H[[2, 3, 4]].mean(axis=1); idio = r.rolling(5).sum(); F = pd.DataFrame({"index push": z(w), "own trend (hedged)": z(idio)}); G = pd.DataFrame({"index push": z(w), "own trend": z(own.rolling(5).sum())})
for a, b in (("2008", "2010-06-30"), ("2010-07-01", "2012-12-31"), ("2008", "2012-12-31")):
    q = slice(a, b); print(a, "| push alone", ols(r.shift(-1)[q], F[["index push"]][q], ["push"]), "| with hedged trend", ols(r.shift(-1)[q], F[q], ["push", "idio"]), "| skip a day", ols(r.shift(-2)[q], F[q], ["push", "idio"]))
print("along the strip: next-day hedged return of year y on last 3 days' hedged moves of each year")
for y in (1, 2, 3, 4, 5): print(y, ols(H[y].shift(-1), pd.DataFrame({k: z(H[k].rolling(3).sum()) for k in D}), [f"y{k}" for k in D]))
