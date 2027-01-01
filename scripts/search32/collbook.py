"""First money test of the collision law, opening to closing auction, fees and auction impact charged (Goyal, Jegadeesh, Wu). Coefficients from earlier years only. 2006-2012. Coarse data."""
import sys; exec(open(__file__.replace("collbook", "coll")).read().split("q = pd.DataFrame")[0])
from netspec.edge.kick import ladder
ex = A["ex"]; cap_ = np.exp(P["cap"].to_numpy()) ; big = cap_ > 3e6                        # cap in $ thousands
op1 = np.where(ex == 3, 66.0, np.where(big, 13.4, 17.0)); cl1 = np.where(ex == 3, np.where(big, 10.2, 12.5), np.where(big, 4.5, 7.4)); imp = (op1 + cl1) / 1e4 / np.sqrt(.01 * av)
spy = np.nanmedian(np.where(ok, day, np.nan), 1)                                          # stand-in for the market's day session
L = np.log10(np.clip(np.where(mb > 0, mb, np.nan), 1e-5, .1)); bins = np.linspace(-4.5, -1, 8); W = lambda l: np.stack([np.interp(l, bins, np.eye(8)[k]) for k in range(8)], -1)
Gc = np.clip(G, -.12, .12); yy = np.clip(dx, -.12, .12); pred = np.full((T, N), np.nan); co = {}
for y in range(2006, 2013):
    tr = u & (yr < y)[:, None] & (yr >= 2004)[:, None] & np.isfinite(L); w = 1 / sd[tr] ** 2; X = W(L[tr]) * Gc[tr][:, None]; b = np.linalg.solve((X * w[:, None]).T @ X + 1e-6 * np.eye(8), (X * w[:, None]).T @ yy[tr]); co[y] = b.round(3).tolist(); te = u & (yr == y)[:, None] & np.isfinite(L); pred[te] = (W(L[te]) * Gc[te][:, None]) @ b
print("slope of day move on overnight move by log10 mass", bins, co[2012])
def run(capital, risk, flat=False, f=pred, mult=1.0):
    rows = []
    for t in np.flatnonzero(yr >= 2006):
        j = np.flatnonzero(np.isfinite(f[t]) & np.isfinite(av[t]) & np.isfinite(imp[t])); n = len(j)
        if n < 5: rows.append((D[t], 0, 0, 0, 0, 0)); continue
        fee = 2e-4 + .005 / A["px"][t, j]; lim = np.minimum(.03 * capital, .005 * av[t, j]); q = ladder(f[t, j], np.zeros(n), fee * mult, imp[t, j] * mult, risk * (1.2 * sd[t, j]) ** 2 / capital, -lim, lim, leave=0.0); c = fee @ np.abs(q) + (imp[t, j] * np.abs(q) ** 1.5).sum(); h = -q.sum(); rows.append((D[t], (q @ day[t, j] + h * spy[t]) / capital, (c + 1e-4 * abs(h)) * mult / capital, np.abs(q).sum() / capital, (q != 0).sum(), h / capital))
    o = pd.DataFrame(rows, columns="d gross cost lev n hedge".split()).set_index("d"); o["net"] = o.gross - o.cost; return o
s = lambda x: round(bt.sharpe(x, 252), 2)
for cap0, risk in ((1e6, 4.), (1e7, 4.), (1e7, 10.), (5e7, 4.)):
    o = run(cap0, risk); h = o.groupby(o.index.year); m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); print(f"capital ${cap0 / 1e6:.0f}M risk {risk}: gross {s(o.gross)} net {s(o.net)} monthly {round(bt.sharpe(m, 12), 2)} | vol {o.net.std() * 252 ** .5:.3f} ret {o.net.mean() * 252:.3f} | leverage {o.lev.mean():.2f} names {o.n.mean():.0f} | gross bps per $ round trip {o.gross.sum() / o.lev.sum() * 1e4:.1f} cost {o.cost.sum() / o.lev.sum() * 1e4:.1f} | net by year", {y: s(x.net) for y, x in h})
