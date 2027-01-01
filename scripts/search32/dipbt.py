"""First money test of the dipole on design years: daily book, industry and beta neutral, trades only in auctions. 2005-2012, stocks trading > $50M a day."""
import numpy as np, pandas as pd, sys
from pathlib import Path
R = Path("data/v2/raw"); S = Path(__file__).parent; d = pd.read_parquet(S / "dip.parquet"); pd.set_option("display.width", 220)
sic = pd.concat([pd.read_parquet(R / f"crsp_{y}.parquet", columns=["permno", "date", "siccd"]) for y in range(2005, 2013)]); d = d.merge(sic, on=["permno", "date"]); d["ind"] = (pd.to_numeric(d.siccd, errors="coerce").fillna(0) // 100).astype(int)
T = np.sort(d.t.unique()); U = np.sort(d.permno.unique()); ti = np.searchsorted(T, d.t); ui = np.searchsorted(U, d.permno); M = lambda c, f=np.nan: (lambda a: (a.__setitem__((ti, ui), d[c].values), a)[1])(np.full((len(T), len(U)), f, "float32"))
day, night, D, dv, pos, morn, aft, nt, rt, fl, kick = (M(c) for c in ("day", "night", "D", "total_dollar_m", "pos", "morn", "aft", "night", "rt", "fl", "kick")); ind = np.zeros(len(U), int); ind[ui] = d.ind.values; adv = pd.DataFrame(dv).rolling(20, min_periods=10).median().values; ok = (adv > 5e7) & np.isfinite(D) & np.isfinite(day)
tot = (1 + np.nan_to_num(day)) * (1 + np.nan_to_num(night)) - 1; mk = np.where(ok, tot, np.nan); mk = np.nanmean(mk, 1); beta = np.full(D.shape, np.nan, "float32")
for t in range(60, len(T), 5): x = mk[t - 60:t] - mk[t - 60:t].mean(); beta[t:t + 5] = np.clip((tot[t - 60:t] * x[:, None]).sum(0) / (x @ x), 0, 3)
vol = pd.DataFrame(tot).rolling(60, min_periods=30).std().shift(1).values
def ranks(x, u): r = pd.Series(np.where(u, x, np.nan)).rank(pct=True).values - .5; return np.nan_to_num(r)
def book(sig, t):                                                               # industry, beta and one-day states taken out, then vol scaled, gross 2
    u = ok[t] & np.isfinite(beta[t]) & np.isfinite(vol[t]); w = np.zeros(len(U))
    if u.sum() < 200: return w
    G = pd.get_dummies(ind[u]).values.astype(float); X = np.c_[G, beta[t, u]] ; y = sig[u]; y = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; w[u] = y; return 2 * w / np.abs(w).sum()
RK = np.stack([ranks(D[t], ok[t]) for t in range(len(T))]); ctr = [np.stack([ranks(x[t], ok[t]) for t in range(len(T))]) for x in (pos, morn, aft, nt, rt, fl, kick)]
PU = np.zeros_like(RK)
for t in range(len(T)):
    u = ok[t]; X = np.c_[np.stack([c[t, u] for c in ctr], 1), np.ones(u.sum())]; PU[t, u] = RK[t, u] - X @ np.linalg.lstsq(X, RK[t, u], rcond=None)[0] if u.sum() > 50 else 0
sh = lambda x: x.mean() / x.std() * 252 ** .5
for lab, Z in (("plain", RK), ("other one-day states out", PU)):
    for K, lam in ((1, 1.), (3, .7), (5, .8), (10, .9)):
        s = sum(lam ** k * np.r_[np.zeros((k, len(U))), Z[:len(T) - k]] for k in range(K)); W = np.stack([book(s[t] * (np.abs(s[t]) > np.quantile(np.abs(s[t][ok[t]]), .6) if ok[t].sum() else 0), t) for t in range(len(T))])
        A = 65; g_close = np.array([W[t - 1] @ tot_ for t, tot_ in zip(range(A, len(T)), np.nan_to_num(tot[A:]))]) ; g_open = np.array([W[t - 2] @ np.nan_to_num(night[t]) + W[t - 1] @ np.nan_to_num(day[t]) for t in range(A, len(T))]); to = np.abs(np.diff(W, axis=0)).sum(1)[A - 2:-1]; g_day = np.array([W[t - 1] @ np.nan_to_num(day[t]) for t in range(A, len(T))])
        row = [f"{n}: gross {x.mean() * 1e4:.1f}bp/day S {sh(x):.1f}, net at 1.5bp {sh(x - to_ * 1.5e-4):.1f}, at 3bp {sh(x - to_ * 3e-4):.1f}" for n, x, to_ in (("trade at the close", g_close, to), ("trade next open", g_open, to), ("day session only", g_day, np.full(len(g_day), 4.)))]; print(f"{lab:26s} K={K:2d} turnover/day {to.mean():.2f} |", " | ".join(row))
