"""First look at the full two-clock data: the cut at 15:40, block lengths, weights, and the response to a move by the step between the clocks."""
from sload import *
base = [f"{k}_{t}" for t in ("c60", "c30", "c10", "f60") for k in ("day", "rw", "rw2", "ras", "rs", "heavy", "light", "arm")] + [f"s{i}_{t}" for t in ("c60", "f60") for i in range(6)] + ["ins_c10", "fill_c10", "n_c10"]; G, days = load(base); U = ok & np.isfinite(G["day_c60"]) & np.isfinite(sd) & (G["fill_c10"] > .8); print("days", len(days), dict(pd.Series(yr[days]).value_counts().sort_index()), "stock-days", int(U.sum()))
for t in ("c60", "f60"):
    for h in (1, 5, 10): C = [clip(G[f"s{z}_{t}"], U) for z in range(6)]; w, s = multi(C, 1, h, U, max(1, h // 4 + 1)); print(f"{t} d{h:2d} response by step (<.1,.1-.2,.2-.35,.35-.6,.6-1,>1): " + "  ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(w, s)), flush=True)
for t in ("c60", "c30", "c10", "f60"): show(G, (f"rw_{t}", f"day_{t}"), U, lab=t)
for k in ("rw2", "ras", "rs"): show(G, (f"{k}_c60", "day_c60"), U, hs=(1, 5), lab=k)
show(G, ("heavy_c60", "light_c60", "day_c60"), U); show(G, ("rw_c60", "day_c60", "ins_c10", "arm_c10"), U)
for y in range(2005, 2013):
    u = U & (yr == y)[:, None]
    if u.any(1).sum() > 20: show(G, ("rw_c60", "day_c60"), u, hs=(1, 5), lab=str(y))
