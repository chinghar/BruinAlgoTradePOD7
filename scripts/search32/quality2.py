"""Large moves while a stock has quoted options (quotes within the 45 days before): do both sources show them?"""
import sys; sys.path[:0] = ["src"]; import numpy as np, pandas as pd; from netspec.edge import quake_eu as eu
U = eu.underlying()
for a, b in ((2004, 2012), (2010, 2023)):
    D, n, M = eu.moves(a, b); u = U[U.date.isin(D) & U.s.isin(n)]; W = np.full((len(D), len(n)), np.nan); best = None
    for _, x in u.groupby("x"):
        w = np.log(x.pivot(index="date", columns="s", values="u").reindex(index=D, columns=n)); dw = (w - w.ffill(limit=5).shift(1)); best = dw if best is None else best.where(best.notna(), dw)
    q_ = u.pivot_table(index="date", columns="s", values="u", aggfunc="size").reindex(index=D, columns=n).notna(); near = q_.rolling(45, min_periods=1).max().shift(1).fillna(0).to_numpy() > 0; rx = M["rx"]; i, j = np.where((np.abs(rx) > .35) & near); t = pd.DataFrame({"date": D[i], "s": n[j], "rx": rx[i, j], "r": M["r"][i, j], "option file": np.expm1(best.to_numpy()[i, j]), "px": M["px"][i, j]}); t["gap"] = (np.log1p(t.rx) - np.log1p(t["option file"])).abs(); print(a, b, "moves beyond 35% with live options:", len(t), "| no option price that day", int(t.gap.isna().sum()), "| both agree", int((t.gap < .1).sum()), "| disagree", int((t.gap > .1).sum())); k = near & best.notna().to_numpy() & np.isfinite(rx); dis = np.abs(np.log1p(rx[k]) - best.to_numpy()[k]); print("  daily moves that disagree by more than 10%:", int((dis > .1).sum()), "of", int(k.sum()))
    print(t[t.gap > .1].sort_values("date").round(3).head(30).to_string()); print(t[t.gap.isna()].sort_values("date").round(3).tail(25).to_string() if b == 2023 else "")
