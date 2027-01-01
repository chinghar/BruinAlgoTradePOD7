"""Pooled book of securities the law was never taught on: Europe and US others (funds, foreign shares, property trusts), second-month (and front-month) straddles. Design years 2006-2012."""
import sys; sys.path.insert(0, "src"); import numpy as np, pandas as pd, pathlib, warnings; warnings.filterwarnings("ignore"); from netspec.edge import quake as q, bt, ratchet; sys.path.insert(0, str(pathlib.Path(__file__).parent)); import oth
K = pathlib.Path("data/v2/raw/quake_panels"); f = K / "others_far_design.parquet"
if not f.exists():
    mv = q.moves; q.moves = oth.moves_others; q.OPT = pathlib.Path("data/v2/raw/quake_far"); Z = q.panel(2004, 2012, "2005-06-01", "2012-12-21"); Z[Z.fri <= "2012-12-21"].to_parquet(f, index=False); q.moves = mv
def load():
    L = []
    for g, far, n in ((0, 1, "far_design"), (0, 0, "design"), (1, 1, "eu_far_2004_2012"), (1, 0, "eu_front_2004_2012"), (2, 1, "others_far_design"), (2, 0, "others_design")): x = pd.read_parquet(K / f"{n}.parquet"); x["g"], x["far"] = g, far; L.append(x[x.y.abs() < 20])
    Z = pd.concat(L, ignore_index=True)
    for a, b in (("s21", "h21"), ("s63", "h63"), ("s252", "h252"), ("h21", "h63"), ("p_h21", "h21"), ("p_h63", "h63")): Z[a] = Z[a].fillna(Z[b])
    Z["T"] = Z.t + 10 ** 9 * (Z.g * 2 + Z.far); return Z.dropna(subset=["h63", "h252", "month", "year", "iv", "y"]).reset_index(drop=True)
def teach(Z, years, span=8, cols=q.LAW, clip=.25):
    """Constants from US common stocks only, separately for each maturity."""
    yr = Z.fri.dt.year.to_numpy(); yc = q.centred(Z.y.clip(-1, 2), Z["T"]).to_numpy(); out, tx = pd.Series(np.nan, Z.index), pd.Series(np.nan, Z.index); u = Z.traded / Z.lev
    for far in (0, 1):
        m = (Z.far == far).to_numpy()
        for a in years:
            past, now = m & (yr < a) & (yr >= a - span) & (Z.g == 0).to_numpy(), m & (yr == a); b, _ = q.budget(Z, past); F = q.forces(Z.assign(t=Z["T"]), b)[cols].to_numpy(); w = np.linalg.solve(F[past].T @ F[past], F[past].T @ yc[past]); out[now] = F[now] @ w; gm = u[past].groupby(Z.n[past]).mean(); tx[now] = Z.n[now].map(gm).fillna(gm.mean())
    return out, tx * Z.lev
def show(lab, z, f, tx, scale=1.):
    o = {c: q.book(z, f * scale, tx, h, bp) for c, h, bp in (("main", .5, 5), ("full", 1, 5), ("doubled", 1, 10))}; print(f"{lab:34s}", " | ".join(f"{c} net {bt.sharpe(x.net, 12):.2f} Lo {ratchet.lo_sharpe(x.net):.2f} n {x.n.mean():.0f}" for c, x in o.items()), {y: round(v * 100) for y, v in o["main"].net.groupby(o["main"].index.year).sum().items()}, {y: round(v * 100) for y, v in o["doubled"].net.groupby(o["doubled"].index.year).sum().items()}, flush=True); return o
if __name__ == "__main__":
    Z = load(); print(Z.groupby(["g", "far"]).agg(n=("y", "size"), hs=("hs", "median"), tr=("traded", "median")).round(3).T.to_string()); f, tx = teach(Z, range(2006, 2013)); f.to_frame("f").assign(tx=tx).to_parquet(K / "pool_design_f.parquet"); ok = f.notna()
    for sc in (1., 1.33, 1.67):
        print("caution factor", round(.6 * sc, 2))
        for lab, k in {"Europe far": (Z.g == 1) & (Z.far == 1), "others far": (Z.g == 2) & (Z.far == 1), "fresh far": (Z.g > 0) & (Z.far == 1), "fresh front": (Z.g > 0) & (Z.far == 0), "fresh both": Z.g > 0, "US common far": (Z.g == 0) & (Z.far == 1)}.items(): k = k & ok; show(lab, Z[k], f[k], tx[k], sc)
