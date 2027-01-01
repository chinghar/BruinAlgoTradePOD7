"""Weekly book on the every-fifth-day sample: signal at 15:40, trade at the close, hold to the next sampled day, all costs. Slip rule against the plain reversal of the day's move and the trade-size version."""
from sload import *
G, days = load(["day_c60", "rw_c60", "rs_c60", "ins_c10", "arm_c10", "fill_c10"]); U = ok & np.isfinite(G["day_c60"]) & np.isfinite(sd) & (G["fill_c10"] > .8); C = {k: clip(G[k], U) for k in G if k != "fill_c10"}
run_ = np.zeros(len(days), bool); gap = np.diff(days); brk = np.flatnonzero(gap > 9); seg = np.split(days, brk + 1); seg = [s for s in seg if len(s) > 15]; print("segments", [(str(D[s[0]].date()), str(D[s[-1]].date()), len(s)) for s in seg])
c_ = 1e-4 + .0025 / pxx + ic_ * np.sqrt(1e7 * 2 / 1450 * .3); rc = np.where(ok, c_, np.nan); rc = np.nan_to_num(rc / np.nanmedian(rc, 1, keepdims=True), nan=1.)
def book(L, band=0., **kw):
    Z = np.zeros((T, N)); dl = [x for s in seg for x in s]; Z[dl] = L[dl]; W = target(Z, size=1 / rc); H = np.zeros((T, N))
    for s in seg:
        e = np.append(s[1:], min(s[-1] + 5, T))
        for a, b in zip(s, e): H[a:b] = W[a]
    o = trade(H, band=band, **kw); m = np.zeros(T, bool)
    for s in seg: m[s[0]:s[-1] + 5] = True
    return o[pd.Series(m, D).reindex(o.index).to_numpy()]
for lab, L in (("slip: .33 rw - .09 day", .33 * C["rw_c60"] - .09 * C["day_c60"]), ("slip + ins + arm", .3 * C["rw_c60"] - .09 * C["day_c60"] + 1.35 * C["ins_c10"] + .45 * C["arm_c10"]), ("only rw - .3 day", C["rw_c60"] - .3 * C["day_c60"]), ("plain: - day", -C["day_c60"]), ("size: .085 rs - .033 day", .085 * C["rs_c60"] - .033 * C["day_c60"]), ("arm alone", C["arm_c10"])):
    print(f"{lab:26s}", line(book(L)), " | $0 impact", s_(book(L, capital=1.).net), " doubled", s_(book(L, mult=2).net), flush=True)
