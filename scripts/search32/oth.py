"""Does the law carry over to securities it was never taught on (funds, foreign shares, property trusts)? Design years 2006-2012, front month, constants of the common stocks."""
import sys; sys.path.insert(0, "src"); import numpy as np, pandas as pd, pathlib, warnings; warnings.filterwarnings("ignore"); from netspec.edge import quake as q, bt, ratchet
K = pathlib.Path("data/v2/raw/quake_panels"); f = K / "others_design.parquet"
def moves_others(y0, y1):
    d = pd.concat([pd.read_parquet(q.RAW / "kick" / f"crsp_others_{y}.parquet", columns=["permno", "date", "prc", "ret"]) for y in range(y0, y1 + 1)]).drop_duplicates(["permno", "date"]); m = q.crsp(y0, y1, ["date", "ret", "shrcd"]); m = m[m.shrcd.isin([10, 11])].groupby("date").ret.median(); lk = pd.read_parquet(q.RAW / "vol/link.parquet"); d = d[d.permno.isin(lk.permno)]
    R, px = d.pivot(index="date", columns="permno", values="ret").reindex(m.index), d.pivot(index="date", columns="permno", values="prc").abs().reindex(m.index); g = px / px.shift(1) - 1; g = g.where((np.log1p(R) - np.log1p(g)).abs() < .1, R); return R.index, R.columns.to_numpy(), dict(px=px.to_numpy("float32"), r=R.to_numpy("float32"), rx=np.nan_to_num(g.to_numpy("float32")), m=m.to_numpy("float32"))
if __name__ == "__main__":
    if not f.exists():
        q.moves = moves_others; Z = q.panel(2004, 2012, "2005-06-01", "2012-12-21"); Z[Z.fri <= "2012-12-21"].to_parquet(f, index=False)
    O = pd.read_parquet(f); C = pd.read_parquet(K / "design.parquet"); C["g"], O["g"] = 0, 1; print("others", len(O), "a day", round(len(O) / O.t.nunique()), "half-spread", O.hs.median().round(3), O.groupby(O.fri.dt.year).size().to_dict()); Y = range(2006, 2013); ok = C.fri.dt.year >= 1998
    Z = pd.concat([C, O], ignore_index=True); yr = Z.fri.dt.year.to_numpy(); out = pd.Series(np.nan, Z.index); T = Z.t + 10 ** 9 * Z.g                        # centred inside each group
    for a in Y:
        past = (yr < a) & (yr >= a - 8) & (Z.g == 0).to_numpy(); now = (yr == a) & (Z.g == 1).to_numpy(); b, _ = q.budget(Z, past); X = q.forces(Z.assign(t=T), b).to_numpy(); y = q.centred(Z.y.clip(-1, 2), T).to_numpy(); w = np.linalg.solve(X[past].T @ X[past], X[past].T @ y[past]); out[now] = X[now] @ w
    k = (Z.g == 1) & out.notna(); z = Z[k]; u = (C.traded / C.lev).groupby(C.n).mean(); tx = z.n.map(u) * z.lev; r = pd.DataFrame({"f": out[k], "y": z.y}).groupby(z.t).rank(); ic = r.f.groupby(z.t).corr(r.y); print("rank skill", round(ic.mean(), 3))
    for lab, h, bp in (("main", .5, 5), ("full", 1, 5), ("doubled", 1, 10)): o = q.book(z, out[k], tx, h, bp); print(lab, "gross", round(bt.sharpe(o.gross, 12), 2), "net", round(bt.sharpe(o.net, 12), 2), "Lo", round(ratchet.lo_sharpe(o.net), 2), "n", round(o.n.mean()), (o.net.groupby(o.index.year).sum() * 100).round(0).to_dict())
