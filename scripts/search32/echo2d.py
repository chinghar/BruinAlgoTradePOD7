"""Two-pulse echo map: after a pulse at day t, does the return of day t-a come back at day t+b, and is there a ridge at a = b? 1997-2012, 1000 most traded stocks."""
import numpy as np, pandas as pd
from pathlib import Path
S = Path(__file__).parent; L = lambda f: pd.read_parquet(S / f"{f}.parquet"); r, dv, prc = L("r"), L("dv"), L("prc"); r, dv, prc = (x.reindex(index=r.index, columns=r.columns) for x in (r, dv, prc))
adv = dv.rolling(20, min_periods=15).mean(); ok = ((adv.rank(axis=1, ascending=False) <= 1000) & (prc.abs() >= 5) & r.notna()).values; x = r.where(ok); mk = x.mean(axis=1); x = r.sub(mk, axis=0); sd = x.rolling(60, min_periods=40).std().shift(1).clip(lower=.004); Z = np.nan_to_num((x / sd).clip(-4, 4).values).astype("float32"); m = (mk / mk.rolling(60).std().shift(1)).fillna(0).values; lv = np.log(dv / dv.rolling(60, min_periods=40).median().shift(1)).values
H = 20; T = range(90, len(r) - H - 1); n = len(T)
pulses = {"sign of today's own move (three-wave)": lambda t: np.sign(Z[t]) * (np.abs(Z[t]) > 1.5), "own big move |z|>2": lambda t: (np.abs(Z[t]) > 2).astype("float32"), "own volume spike >2.5x": lambda t: (np.nan_to_num(lv[t]) > .92).astype("float32"), "market shock |z|>2": lambda t: np.full(Z.shape[1], float(abs(m[t]) > 2), "float32"), "market shock up": lambda t: np.full(Z.shape[1], float(m[t] > 2), "float32"), "market shock down": lambda t: np.full(Z.shape[1], float(m[t] < -2), "float32")}
base = np.empty((n, H, H)); 
for i, t in enumerate(T): u = ok[t]; base[i] = Z[t - H:t][::-1][:, u] @ Z[t + 1:t + H + 1][:, u].T / u.sum()
B = base.mean(0); I, J = np.indices((H, H)); pd.set_option("display.width", 220)
for k, f in pulses.items():
    C = np.full((n, H, H), np.nan)
    for i, t in enumerate(T):
        w = f(t) * ok[t]; s = np.abs(w).sum()
        if s > 5: C[i] = (Z[t - H:t][::-1] * w) @ Z[t + 1:t + H + 1].T / s - (0 if "sign" in k else B)
    C = C[np.isfinite(C[:, 0, 0])]; M = C.mean(0); se = C.std(0) / len(C) ** .5; dg = C[:, np.arange(H), np.arange(H)]; near = np.stack([C[:, a, b] for a in range(H) for b in range(H) if 0 < abs(a - b) <= 2]).mean(0); rid = dg.mean(1) - near; r3 = dg[:, 2:].mean(1) - np.stack([C[:, a, b] for a in range(2, H) for b in range(2, H) if 0 < abs(a - b) <= 2]).mean(0)
    print(f"\n{k}: days {len(C)}; ridge a=b minus neighbours x1e3 {rid.mean() * 1e3:.2f} (t {rid.mean() / rid.std() * len(C) ** .5:.1f}), from a=3 on {r3.mean() * 1e3:.2f} (t {r3.mean() / r3.std() * len(C) ** .5:.1f}); all cells mean {M.mean() * 1e3:.2f}"); tt = M / se; print("t-values, rows a=1..10 (days before), columns b=1..10 (days after)"); print(pd.DataFrame(tt[:10, :10].round(1), index=range(1, 11), columns=range(1, 11)).to_string()); top = np.dstack(np.unravel_index(np.argsort(-np.abs(tt).ravel())[:8], (H, H)))[0]; print("largest cells (a,b,corr x1e3,t):", [(int(a) + 1, int(b) + 1, round(float(M[a, b]) * 1e3, 1), round(float(tt[a, b]), 1)) for a, b in top])
