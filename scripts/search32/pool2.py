"""Pooled fresh far-month book with the tightest strike; teachers: US common stocks alone, or every group's own past as well; budget clip; caution factor."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); from pool import *
def load2(names=("far_tight", "eu_far_tight", "others_far_tight")):
    L = []
    for g, n in enumerate(names): x = pd.read_parquet(K / f"{n}.parquet"); x["g"], x["far"] = g, 1; L.append(x[x.y.abs() < 20])
    Z = pd.concat(L, ignore_index=True)
    for a, b in (("s21", "h21"), ("s63", "h63"), ("s252", "h252"), ("h21", "h63"), ("p_h21", "h21"), ("p_h63", "h63")): Z[a] = Z[a].fillna(Z[b])
    Z["T"] = Z.t + 10 ** 9 * Z.g; return Z.dropna(subset=["h63", "h252", "month", "year", "iv", "y"]).reset_index(drop=True)
def teach2(Z, years, span=8, own=0., cols=q.LAW):
    """own > 0: each group's constants are a mix of the US constants and those of its own past (weight own), once it has two years of past."""
    yr = Z.fri.dt.year.to_numpy(); yc = q.centred(Z.y.clip(-1, 2), Z["T"]).to_numpy(); out, tx, G = pd.Series(np.nan, Z.index), pd.Series(np.nan, Z.index), Z.g.to_numpy(); u = Z.traded / Z.lev
    for a in years:
        past = (yr < a) & (yr >= a - span) & (G == 0); b, _ = q.budget(Z, past); F = q.forces(Z.assign(t=Z["T"]), b)[cols].to_numpy(); w0 = np.linalg.solve(F[past].T @ F[past], F[past].T @ yc[past])
        for g in (0, 1, 2):
            now = (yr == a) & (G == g); w, pg = w0, (yr < a) & (yr >= a - span) & (G == g); gm = u[past].groupby(Z.n[past]).mean()
            if g and own and len(np.unique(yr[pg])) >= 2: A = F[pg]; w1 = np.linalg.lstsq(A, yc[pg], rcond=None)[0]; w = (1 - own) * w0 + own * w1; gm = u[pg].groupby(Z.n[pg]).mean()
            out[now] = F[now] @ w; tx[now] = Z.n[now].map(gm).fillna(gm.mean())
    return out, tx * Z.lev
if __name__ == "__main__":
    Z = load2()
    for own in (0., .5, 1.):
        f, tx = teach2(Z, range(2006, 2013), own=own); ok = f.notna(); r = pd.DataFrame({"f": f[ok], "y": Z.y[ok]}).groupby(Z["T"][ok]).rank(); ic = r.f.groupby(Z["T"][ok]).corr(r.y); print("own past", own, "rank skill by group", ic.groupby(ic.index // 10 ** 9).mean().round(3).to_dict())
        for sc in ((1., 1.33) if own < 1 else (1.,)):
            for lab, k in {"Europe": Z.g == 1, "others": Z.g == 2, "fresh": Z.g > 0}.items(): k = k & ok; show(f"  {lab} caution {.6 * sc:.1f}", Z[k], f[k], tx[k], sc)
    f, tx = teach2(Z, range(2003, 2013)); k = f.notna() & (Z.g == 0); show("US common 2003-12", Z[k], f[k], tx[k])
