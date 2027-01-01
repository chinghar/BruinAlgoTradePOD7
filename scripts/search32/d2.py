"""Dark mass on all design years: kinds, reference price, mass law, years, and books. Off-market prints of day t; books enter at the close of t (small peek) and at the close of t+1 (none)."""
from dpan import *
import traceback
d, days = prints(); I = daily(["avg_price_m", "vw_price_m", "price_high_m", "price_low_m", "total_vol_m", "oprc", "cprc"]); print("days", len(days), D[days[0]].date(), D[days[-1]].date(), "prints", len(d))
at = lambda a: a[d.i.to_numpy(), d.j.to_numpy()]; s0 = at(sd); V_ = at(I["total_vol_m"]); advs = pd.DataFrame(I["total_vol_m"]).rolling(20, min_periods=10).median().shift().to_numpy(); pc = np.vstack([np.full((1, N), np.nan), I["cprc"][:-1]])
d["x"] = np.log(at(I["avg_price_m"]) / d.p) / s0; d["xc"] = np.log(at(I["cprc"]) / d.p) / s0; d["xo"] = np.log(at(I["oprc"]) / d.p) / s0; d["xp"] = np.log(at(pc) / d.p) / s0; d["m"] = d.v / V_; d["ma"] = d.v / at(advs); d = d[np.isfinite(d.x) & np.isfinite(d.m) & np.isfinite(d.ma) & (np.abs(d.x) < 8)].copy(); d["out"] = (d.p > at(I["price_high_m"]) * 1.0005) | (d.p < at(I["price_low_m"]) * .9995)
U = ok & np.isfinite(I["avg_price_m"]); U[~np.isin(np.arange(T), days)] = False; c3 = lambda q: np.clip(q, -3, 3); H = ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10))
def show(lab, x): q = z(x); c = np.abs(x[U]) > 0; print(f"{lab:46s} {c.mean():4.2f}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(q, a, b, U)) for a, b in H), flush=True); return q
def sec(f):
    try: f()
    except Exception: traceback.print_exc()
def kinds():
    print("\nKINDS"); show("all kinds", grid(d, d.m.clip(upper=.5) * c3(d.x)))
    for k in KN: s = d.k == k; show(KN[k], grid(d[s], d.m[s].clip(upper=.5) * c3(d.x[s])))
    for t in TN: s = (d.k == 1) & (d.t == t); show("average price, " + TN[t], grid(d[s], d.m[s].clip(upper=.5) * c3(d.x[s])))
    for o in (0, 1): s = d.out == bool(o); show(("inside", "outside")[o] + " the day's range", grid(d[s], d.m[s].clip(upper=.5) * c3(d.x[s])))
def refs():
    print("\nREFERENCE PRICE AND MASS LAW (all kinds)")
    for lab, c in (("day's mean price", "x"), ("close", "xc"), ("open", "xo"), ("previous close", "xp")): show("from " + lab, grid(d, d.m.clip(upper=.5) * c3(d[c])))
    for lab, w in (("sign only, mass share", d.m.clip(upper=.5) * np.sign(d.x)), ("distance only", c3(d.x)), ("mass over usual volume", d.ma.clip(upper=1) * c3(d.x)), ("root mass", d.m ** .5 * c3(d.x)), ("mass alone", d.m.clip(upper=.5))): show(lab, grid(d, w))
def years():
    print("\nBY YEAR, days 2-10, % of a daily sd per one sd"); Q = {"all": grid(d, d.m.clip(upper=.5) * c3(d.x))}
    for k in (1, 2, 3, 4): s = d.k == k; Q[KN[k]] = grid(d[s], d.m[s].clip(upper=.5) * c3(d.x[s]))
    for l, x in Q.items(): q = z(x); print(f"{l:22s}", {int(y): tuple(round(float(v), 1) for v in slope(q, 2, 10, U & (yr == y)[:, None])) for y in np.unique(yr[days])}, flush=True)
def books():
    print("\nBOOKS, $10M, all costs"); G_ = {"all": grid(d, d.m.clip(upper=.5) * c3(d.x)), "all, usual volume": grid(d, d.ma.clip(upper=1) * c3(d.x))}; s = d.k == 1; G_["average price"] = grid(d[s], d.m[s].clip(upper=.5) * c3(d.x[s])); s = d.k != 1; G_["other kinds"] = grid(d[s], d.m[s].clip(upper=.5) * c3(d.x[s]))
    for l, x in G_.items():
        for hl in (5, 10, 20, 40):
            W = target(decay(z(x), hl))
            for lag in (0, 1): print(f"{l:20s} half-life {hl:<3} lag {lag}", line(trade(W, "close", lag=lag)), flush=True)
for f in (kinds, refs, years, books): sec(f)
