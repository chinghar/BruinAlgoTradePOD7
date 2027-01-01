"""European sector and country futures as coupled oscillators: do gaps fade or ring, and is the coupling one-way (non-reciprocal)? Entry one close after the signal. Dividend strip against its index. To 2012."""
import numpy as np, pandas as pd
O = "data/v2/raw/futures_eu/"; d = pd.read_parquet(O + "design.parquet"); nm = pd.read_parquet(O + "names.parquet").set_index("securityid").issuer
v = d.groupby(["id", "fut", "ex"]).vol.sum(); d["ttm"] = (d.expiration - d.date).dt.days
def front(i, lo=6, hi=130):
    x = d[(d.id == i)]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))); x = x[x.ttm.between(lo, hi)].sort_values(["date", "ttm"]).drop_duplicates("date"); return x.set_index("date").r
eq = [i for i in d.id.unique() if str(nm.get(i)).startswith(("STXE6", "ESTX", "DAX", "CAC", "FTSE 100", "OMXS30", "AEX", "SMI OHNE", "S&P / MIB", "IBEX", "MID CAP", "TECDAX")) and "DIV" not in nm[i] and "DVP" not in nm[i]]
R = pd.DataFrame({nm[i]: front(i) for i in eq}); R = R[R.index >= "2005-01-01"]; R = R.loc[:, R["2006-10-15":].notna().mean() > .9]; R = R[R.notna().sum(1) > 15].clip(-.2, .2); stale = (R == 0).mean(); R = R.loc[:, stale < .05]; print(R.shape, "zero share max", stale.max().round(3)); print(list(R.columns))
B = (R.rolling(250, min_periods=120).cov(R.mean(1)).div(R.mean(1).rolling(250, min_periods=120).var(), axis=0)).shift(1); X = (R - B.mul(R.mean(1), axis=0)); X = X.sub(X.mean(1), axis=0); sd = X.rolling(120, min_periods=60).std().shift(1); XZ = (X / sd).clip(-5, 5)
def book(W, cost=2e-4, lag=1):                                    # W: weights known at a close, traded `lag` closes later
    W = W.sub(W.mean(1), axis=0); W = W.div(W.abs().sum(1), axis=0) * 2; w = W.shift(lag); g = (w.shift(1) * R).sum(1); t = (w - w.shift(1)).abs().sum(1).shift(1); n = g - cost * t; n = n["2006-10-15":]; g = g["2006-10-15":]; s = lambda a: a.mean() / a.std() * 252 ** .5
    return f"gross {s(g):+.2f} net {s(n):+.2f} (06-09 {s(n[:'2009-09']):+.2f}, 09-12 {s(n['2009-10':]):+.2f}) turn {t.mean():.2f}"
for k in (1, 3, 5, 10, 21, 42, 63, 126, 250):
    G = XZ.rolling(k, min_periods=k).mean() * k ** .5 / sd; print("gap", k, "ring/momentum, traded next close", book(G, lag=1), "| same close", book(G, lag=0))
# one-way coupling: lagged covariance split in symmetric and antisymmetric parts, walk-forward
Z = XZ.fillna(0).to_numpy(); T, N = Z.shape
for k in (1, 5):
    Y = pd.DataFrame(Z).rolling(k).sum().to_numpy(); out = {a: np.full((T, N), np.nan) for a in ("full", "sym", "odd")}
    for t in range(300, T):
        if (t - 300) % 20 == 0:
            a = max(0, t - 750); P, F = np.nan_to_num(Y[a:t - k - 1]), np.nan_to_num(Y[a + k + 1:t]); C = P.T @ P / len(P); L = P.T @ F / len(P); lam = .5 * np.trace(C) / N; Ci = np.linalg.inv(C + lam * np.eye(N)); K = Ci @ L; Ks, Ka = (K + K.T) / 2, (K - K.T) / 2
        z = np.nan_to_num(Y[t]); out["full"][t], out["sym"][t], out["odd"][t] = z @ K, z @ Ks, z @ Ka
    for a, o in out.items(): print("coupling", k, a, book(pd.DataFrame(o, R.index, R.columns) / sd, lag=1))
# dividend strip
idx = front(504880).rename("idx"); x = d[(d.id == 712879)].sort_values(["fut", "date"]).copy(); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))); x["yr"] = x.expiration.dt.year - x.date.dt.year; D = x[x.yr.between(1, 5)].pivot_table(index="date", columns="yr", values="r").clip(-.2, .2)
M = D.join(idx).dropna(subset=["idx"]); print("dividend strip: days", len(M), "vol/day", x.groupby("date").vol.sum().median())
for y in (1, 2, 3, 4):
    A = pd.DataFrame({f"i{l}": M.idx.shift(l) for l in range(0, 6)} | {"own1": M[y].shift(1), "own5": M[y].shift(2).rolling(5).sum()}); A["y"] = M[y]; A = A.dropna(); b, *_ = np.linalg.lstsq(np.c_[np.ones(len(A)), A.drop(columns="y")], A.y, rcond=None); e = A.y - np.c_[np.ones(len(A)), A.drop(columns="y")] @ b; V = np.linalg.inv(np.c_[np.ones(len(A)), A.drop(columns="y")].T @ np.c_[np.ones(len(A)), A.drop(columns="y")]) * e.var(); print(y, " ".join(f"{c} {u:+.3f}({u/s:+.1f})" for c, u, s in zip(A.columns[:-1], b[1:], np.sqrt(np.diag(V))[1:])), "sd", round(M[y].std() * 100, 2))
