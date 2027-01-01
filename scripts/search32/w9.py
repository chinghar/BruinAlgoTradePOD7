"""Torque against its closest earlier work, APB (average price bias, Orient Securities 2019: log of time-weighted over volume-weighted price). What does the trade-level part add? Trades to 15:40, all days pulled so far."""
from w6 import *
U = ok & np.isfinite(DD) & np.isfinite(V["D3"]) & np.isfinite(last); print("days", len(days), dict(pd.Series(yr[days]).value_counts().sort_index()), "stock-days", int(U.sum()))
apb = np.log(G["tw"] / G["vw"]); pull = np.log(G["vw"] / last); X = {"APB (clock over mass)": apb, "arm (crowd over mass)": DD, "minute part": G["a1"], "crowd over clock": np.log(G["p"] / G["tw"]), "pull": pull}; C = {k: clip(x, U) for k, x in X.items()}
print("correlation APB, arm", np.corrcoef(C["APB (clock over mass)"][U], C["arm (crowd over mass)"][U])[0, 1].round(3), " APB, minute part", np.corrcoef(C["APB (clock over mass)"][U], C["minute part"][U])[0, 1].round(3)); show = lambda ks, h: "  ".join(f"{k.split(' (')[0]} {a:.2f}±{b:.2f} (t {a / b:.1f}, {a * C[k][U].std() * 100:.2f})" for k, a, b in zip(ks, *multi([C[k] for k in ks], 1, h, U, max(1, h // 3 + 1))))
for h in (1, 5, 10):
    print(f"to day {h}")
    for ks in (["APB (clock over mass)"], ["arm (crowd over mass)"], ["APB (clock over mass)", "arm (crowd over mass)"], ["APB (clock over mass)", "arm (crowd over mass)", "pull"], ["APB (clock over mass)", "minute part", "pull"]): print("   ", show(ks, h), flush=True)
