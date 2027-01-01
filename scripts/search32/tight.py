"""Same panels, but each stock trades the strike with the tightest quotes (within 5% of the close) instead of the nearest one; the signal still reads the at-the-money volatility. Design years."""
import sys, pathlib; sys.path.insert(0, "src"); sys.path.insert(0, str(pathlib.Path(__file__).parent)); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore"); from netspec.edge import quake as q; import oth, eu
K = pathlib.Path("data/v2/raw/quake_panels"); old, old_eu = q.straddles, eu.pairs
def pick(near, all_):
    """near: nearest strike a stock (for the volatility seen); all_: every strike. Keep the near volatility, trade the tightest."""
    b = all_.sort_values("hs").drop_duplicates("j").set_index("j"); n = near.set_index("j"); b["iv_near"] = n.iv.reindex(b.index); return b.reset_index()
def us(x, lk, names, px, d):
    x = x.merge(lk, on="secid"); x = x[(x.sdate <= d) & (x.edate >= d)]; x["j"] = np.searchsorted(names, x.permno); x = x[x.j < len(names)]; x = x[names[x.j] == x.permno]; x["S"] = px[x.j].astype(float); c, p = (x[x.cp == s] for s in "CP"); m = c.merge(p, on=["j", "secid", "k"], suffixes=("", "_p")); m["off"] = np.log(m.k / m.S).abs(); m = m[m.off < .05].sort_values(["score", "off"]); m = m.merge(m.drop_duplicates("j")[["j", "secid"]], on=["j", "secid"]); m["mid"] = (m.bid + m.ask + m.bid_p + m.ask_p) / 2; m["hs"] = (m.ask - m.bid + m.ask_p - m.bid_p) / 2 / m.mid
    o = pd.DataFrame({"j": m.j, "k": m.k, "S": m.S, "mid": m.mid, "hs": m.hs, "iv": np.where((m.iv > 0) & (m.iv_p > 0), (m.iv + m.iv_p) / 2, np.nan), "volume": np.minimum(m.vol, m.vol_p), "oi": np.minimum(m.oi, m.oi_p), "off": m.off}); near = o.sort_values("off").drop_duplicates("j"); o = o[o.iv > 0]; return pick(near, o)
def eur(x, names, d):
    x = x[x.s.isin(names)]; c, p = (x[x.cp == s] for s in "CP"); m = c.merge(p, on=["s", "x", "k", "fri"], suffixes=("", "_p")); m["off"] = np.log(m.k / m.u).abs(); m = m[m.off < .05]; m["mid"] = (m.bid + m.ask + m.bid_p + m.ask_p) / 2; m["hs"] = (m.ask - m.bid + m.ask_p - m.bid_p) / 2 / m.mid; o = pd.DataFrame({"j": np.searchsorted(names, m.s), "k": m.k, "S": m.u.astype(float), "mid": m.mid, "hs": m.hs, "iv": np.where((m.iv > 0) & (m.iv_p > 0), (m.iv + m.iv_p) / 2, np.nan), "volume": np.minimum(m.vol, m.vol_p), "oi": np.minimum(m.oi, m.oi_p), "off": m.off}); near = o.sort_values("off").drop_duplicates("j"); o = o[o.iv > 0]; return pick(near, o)
def patch():
    """The volatility seen on the signal day is that of the nearest strike: the panels keep `iv` of yesterday's table, so yesterday's table must carry it."""
    src = pathlib.Path("src/netspec/edge/quake.py").read_text()
    return src
if __name__ == "__main__":
    which = sys.argv[1]
    class T(pd.DataFrame): pass
    def wrap(fn):
        def g(*a):
            m = fn(*a); m.attrs["near"] = m.set_index("j").iv_near; return m
        return g
    # both builders read `m.set_index("j").iv` for the next day's signal: give them the near volatility through a column swap
    import types
    code = pathlib.Path("src/netspec/edge/quake.py").read_text().replace('(fri, t, m.set_index("j").iv)', '(fri, t, m.set_index("j").iv_near)'); mod = types.ModuleType("qt"); mod.__file__ = "src/netspec/edge/quake.py"; exec(compile(code, "qt", "exec"), mod.__dict__); mod.straddles = us
    if which == "us": mod.OPT = pathlib.Path("data/v2/raw/quake_far"); Z = mod.panel(1997, 2012, "1998-07-01", "2012-12-21"); Z[Z.fri <= "2012-12-21"].to_parquet(K / "far_tight.parquet", index=False)
    if which == "others": mod.moves = oth.moves_others; mod.OPT = pathlib.Path("data/v2/raw/quake_far"); Z = mod.panel(2004, 2012, "2005-06-01", "2012-12-21"); Z[Z.fri <= "2012-12-21"].to_parquet(K / "others_far_tight.parquet", index=False)
    if which == "eu":
        ec = pathlib.Path(eu.__file__).read_text().replace('(fri, t, m.set_index("j").iv)', '(fri, t, m.set_index("j").iv_near)').replace("eu_{'far' if far else 'front'}_{y0}_{y1}", "eu_far_tight"); e2 = types.ModuleType("eut"); e2.__file__ = eu.__file__; exec(compile(ec, "eut", "exec"), e2.__dict__); e2.pairs = eur; Z = e2.panel(2004, 2012, True, "2012-12-21")
    print(which, len(Z), "half-spread", Z.hs.median().round(4), "traded", Z.traded.median().round(1))
