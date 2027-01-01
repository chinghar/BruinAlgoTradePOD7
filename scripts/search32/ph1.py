"""Phase slip: straddles whose expiry lies close to the expected report. Upper bound with the true date, then a forecast from the company's own cycle and its peers' slip. 1998-2012."""
import numpy as np, pandas as pd, scipy.sparse as sp
from netspec.edge import quake as q, heat
D, names, M = q.moves(1997, 2012); E = q.reports(D, names); day = D.to_numpy().astype("datetime64[D]").astype(int)
Z = pd.read_parquet("data/v2/raw/quake_panels/design.parquet"); Z = Z[Z.y.abs() < 20]; ex = Z.fri.to_numpy().astype("datetime64[D]").astype(int); td = Z.date.to_numpy().astype("datetime64[D]").astype(int); Z["j"] = np.searchsorted(names, Z.permno)
Z["gap"] = ex - (td + Z.next)                                      # days from the expected report to expiry; positive = expected inside the life
A = {j: np.sort(g.day.to_numpy()) for j, g in E.groupby("j")}; act = np.full(len(Z), np.nan); pos = {j: i for j, i in Z.groupby("j").indices.items()}
slip = []                                                          # every report: day, expected day, slip
for j, a in A.items():
    k = np.searchsorted(a, a - 364 - 20); near = []
    for x in a:
        c = a[np.abs(a - (x - 364)) <= 30]; near.append(c[np.argmin(np.abs(c - (x - 364)))] + 364 if len(c) else np.nan)
    slip.append(pd.DataFrame({"j": j, "day": a, "exp": near}))
    if j in pos:
        i = pos[j]; n = np.searchsorted(a, td[i], side="right"); act[i] = np.where(n < len(a), a[np.minimum(n, len(a) - 1)], np.nan)
Z["inside"] = act <= ex; Z["actgap"] = ex - act; P = pd.concat(slip).dropna(); P["slip"] = P.day - P.exp; print("slip", P.slip.describe().round(2).to_dict(), "within 1 day", round((P.slip.abs() <= 1).mean(), 2), "over 5", round((P.slip.abs() > 5).mean(), 2))
W = Z[(Z.gap.abs() <= 14) & act.__ge__(0) & (Z.actgap.abs() <= 45)].copy(); W["x"] = W.y.clip(-1, 3) - Z.y.clip(-1, 3).groupby(Z.t).mean().reindex(W.t).to_numpy(); W["ivx"] = W.iv - np.log(np.exp(W.h252)); W["sub"] = np.where(W.date < "2006", "98-05", "06-12")
W["exp_in"] = W.gap >= 0; print(W.groupby(["sub", "exp_in", "inside"]).agg(n=("x", "size"), names=("permno", "nunique"), ret=("x", "mean"), iv=("ivx", "mean"), hs=("hs", "mean")).round(3).to_string())
W["lead"] = pd.cut(W.n, [6, 9, 12, 16, 30]); print(W[W["sub"] == "06-12"].groupby(["lead", "exp_in", "inside"], observed=True).agg(n=("x", "size"), ret=("x", "mean"), iv=("ivx", "mean")).round(3).to_string())
def t_(g): 
    m = g.groupby("fri").x.mean(); return f"{m.mean():+.3f} (t {m.mean()/m.std()*len(m)**.5:+.1f}, {len(m)})"
for s in ("98-05", "06-12"):
    for a in (True, False): print(s, "expected in" if a else "expected out", "| slipped out" if a else "| slipped in", t_(W[(W["sub"] == s) & (W.exp_in == a) & (W.inside != a)]), "| as expected", t_(W[(W["sub"] == s) & (W.exp_in == a) & (W.inside == a)]))
W.drop(columns="lead").to_parquet("scratch/ph1.parquet"); P.to_parquet("scratch/slips.parquet")
