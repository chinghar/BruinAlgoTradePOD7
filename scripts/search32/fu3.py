"""Creep of dividend futures after index moves: kernel walk-forward, hedged with the index, by contract year, with costs and a stale-price check. To 2012."""
import numpy as np, pandas as pd
exec(open("scratch/fu2.py").read().split("eq = [")[0])
idx, ft = front(504880), front(506528); s = lambda a: a.mean() / a.std() * 252 ** .5
def strip(i):
    x = d[d.id == i]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]).copy(); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))).clip(-.2, .2); x["yr"] = x.expiration.dt.year - x.date.dt.year; return x
for nmi, i, ix in (("ESTX50 div", 712879, idx), ("FTSE div", 737830, ft)):
    x = strip(i); V = x.pivot_table(index="date", columns="yr", values="vol", aggfunc="sum"); D = x.pivot_table(index="date", columns="yr", values="r"); P = x.pivot_table(index="date", columns="yr", values="px"); print(nmi, "median volume", V.median().round(0).to_dict(), "share of days unchanged", (D == 0).mean().round(2).to_dict(), "price", P.median().round(0).to_dict())
    for y in (1, 2, 3, 4):
        M = pd.DataFrame({"d": D[y], "x": ix, "v": V[y]}).dropna(subset=["x", "d"]); X = np.column_stack([M.x.shift(l) for l in range(6)]); f = np.full(len(M), np.nan); beta = f.copy()
        for t in range(200, len(M)):
            a = max(6, t - 500); b = np.linalg.lstsq(X[a:t], M.d.to_numpy()[a:t], rcond=None)[0]; beta[t] = b[0]; f[t] = sum(b[l] * M.x.iloc[t + 1 - l] for l in range(1, 6)) if t + 1 < len(M) else np.nan
        f2 = np.full(len(M), np.nan)                               # entered one close later: only the lags that are left
        for t in range(200, len(M) - 2): f2[t + 1] = f[t + 1] if np.isfinite(f[t + 1]) else 0
        o = []
        for lag in (0, 1):
            for c in (0, .001, .002):
                F = pd.Series(f, M.index).shift(lag); pos = np.zeros(len(M)); p = 0
                for t in range(len(M)):
                    h = F.iloc[t]
                    if np.isfinite(h): p = np.sign(h) if abs(h) > max(2 * c, .0005) else (p if p * h > 0 else 0)
                    pos[t] = p
                pos = pd.Series(pos, M.index); res = M.d - pd.Series(beta, M.index).shift(1) * M.x; g = pos.shift(1) * res; n = g - c * pos.diff().abs().shift(1); n, g = n.iloc[205:], g.iloc[205:]; o.append(f"lag{lag} cost{c*1e4:.0f}bp {s(n):+.2f} ({n.mean()*252*100:+.1f}%/yr, in {float((pos!=0).mean()):.2f}, trades {pos.diff().abs().sum():.0f})")
        act = M.v > 500; A = pd.DataFrame({f"i{l}": M.x.shift(l) for l in range(5)}).assign(y=M.d)[act & act.shift(1, fill_value=False)].dropna(); b, *_ = np.linalg.lstsq(A.drop(columns="y"), A.y, rcond=None); e = A.y - A.drop(columns="y") @ b; se = np.sqrt(np.diag(np.linalg.inv(A.drop(columns="y").T @ A.drop(columns="y"))) * e.var())
        print(" ", y, " | ".join(o)); print("    only days with volume (", len(A), "):", " ".join(f"{u:+.2f}({u/z:+.1f})" for u, z in zip(b, se)))
