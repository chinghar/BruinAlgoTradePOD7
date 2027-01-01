"""Second-month straddles, common stocks, design years: panel, law walked forward, book at three cost levels."""
import sys; sys.path.insert(0, "src"); import numpy as np, pandas as pd, pathlib, warnings; warnings.filterwarnings("ignore"); from netspec.edge import quake as q, bt, ratchet
K = pathlib.Path("data/v2/raw/quake_panels"); f = K / "far_design.parquet"
if not f.exists():
    q.OPT = pathlib.Path("data/v2/raw/quake_far"); Z = q.panel(1997, 2012, "1998-07-01", "2012-12-21"); Z[Z.fri <= "2012-12-21"].to_parquet(f, index=False)
Z = pd.read_parquet(f); Y = range(2003, 2013); k = Z.fri.dt.year.isin(Y); print("rows", len(Z), "a day", round(len(Z) / Z.t.nunique()), "hs", Z.hs.median().round(3), "traded", Z.traded.median().round(1), "n", Z.n.median(), "sd", Z.y.std().round(3), "lev", Z.lev.median().round(1))
tx = q.expected_trading(Z, Y); fc, W = q.walk(Z, Y); print(pd.DataFrame(W).drop("heat").astype(float).round(3).to_string()); r = pd.DataFrame({"f": fc[k], "y": Z.y[k]}).groupby(Z.t[k]).rank(); ic = r.f.groupby(Z.t[k]).corr(r.y); print("rank skill", ic.groupby(ic.index // 10000).mean().round(3).to_dict())
for lab, h, bp in (("main", .5, 5), ("full", 1, 5), ("doubled", 1, 10)): o = q.book(Z[k], fc[k], tx[k], h, bp); l = o.net[o.index.year >= 2008]; print(lab, "gross", round(bt.sharpe(o.gross, 12), 2), "net", round(bt.sharpe(o.net, 12), 2), "Lo", round(ratchet.lo_sharpe(o.net), 2), "2008-12", round(bt.sharpe(l, 12), 2), "n", round(o.n.mean()), (o.net.groupby(o.index.year).sum() * 50).round(0).to_dict())
