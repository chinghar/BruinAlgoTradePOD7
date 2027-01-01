"""How much of the torque's forecast is thrown away by industry neutrality? Earlier days D1, today D3, half-life 10."""
from dpan import *
import openbk
V = arms(); Q = {k: z(np.clip(V[k] / sd, -1.5, 1.5), U=ok) for k in ("D1", "D3")}; a = .5 ** .1; L = np.vstack([np.zeros((1, N)), a * decay(Q["D1"], 10)[:-1]]) + Q["D3"]; ind0 = openbk.ind.copy()
W1 = target(L); o1 = trade(W1, "close"); print("industry neutral              ", line(o1), "vol", round(o1.net.std() * 252 ** .5, 4), flush=True)
openbk.ind = np.zeros(N, int); W2 = target(L); o2 = trade(W2, "close"); print("market and style neutral only ", line(o2), "vol", round(o2.net.std() * 252 ** .5, 4), flush=True)
cnt = np.stack([(ok[:, ind0 == g_]).sum(1) for g_ in range(ind0.max() + 1)], 1); M = np.stack([(L * ok)[:, ind0 == g_].sum(1) for g_ in range(ind0.max() + 1)], 1) / np.maximum(cnt, 1); M = np.where(cnt >= 5, M, 0); Lp = M[:, ind0] * ok
o3 = trade(target(Lp), "close"); print("industry averages only        ", line(o3), "vol", round(o3.net.std() * 252 ** .5, 4), "corr with industry-neutral", round(float(np.corrcoef(o1.net, o3.net)[0, 1]), 2), flush=True)
openbk.ind = ind0
for w in (.5, 1.0):
    x = o1.net / o1.net.std() + w * o3.net / o3.net.std(); print("sum with weight", w, s_(x), round(bt.sharpe(x.groupby(x.index + pd.offsets.MonthEnd(0)).sum(), 12), 2))
