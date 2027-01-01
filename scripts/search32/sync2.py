"""Is the out-of-step part just a known trait times the day's move? Traits: number of trades, dollar volume, volatility, price, unusual volume, trade size, the stock's usual out-of-stepness."""
from sync import *
d = table(); G = {c: put(d, c) for c in d.columns if c not in ("permno", "date", "src", "B")}; isb = put(d.assign(z=(d.src == "bins") * 1.), "z"); U = ok & np.isfinite(G["day"]) & np.isfinite(sd) & (G["fill"] > .8)
def zz(x): y = np.where(U & np.isfinite(x), x, np.nan); y = y - np.nanmean(y, 1, keepdims=True); return np.nan_to_num(y / np.nanstd(y, 1, keepdims=True))
ln, lv = np.log(np.maximum(G["n"], 1)), np.log(np.maximum(G["v"] * np.where(px > 0, px, np.nan), 1)); day = G["day"]; cl = zz(G["clump"]); own = np.full((T, N), np.nan); dl = np.flatnonzero(U.any(1))
for q, i in enumerate(dl): w = dl[max(0, q - 12):q]; own[i] = np.nanmean(np.where(U[w], G["clump"][w], np.nan), 0) if len(w) >= 4 else np.nan
T_ = {"trades": ln, "adv": np.log(adv), "sd": np.log(sd), "price": np.log(np.where(px > 0, px, np.nan)), "unusual volume": lv - np.log(adv), "trade size": lv - ln, "usual clump": own}; X = {f"day x {k}": day * zz(v) for k, v in T_.items()}; X["day"] = day; X["ins"] = G["ins"]; X["arm"] = G["arm"]
for k in ("r|dg|", "r |size|", "r|g|"):
    for h in (1, 5, 10): C = {a: clip(b, U) for a, b in {k: G[k], **X}.items()}; w, s = multi(list(C.values()), 1, h, U, max(1, h // 4 + 1)); print(f"d{h:2d} " + "  ".join(f"{a} {p * C[a][U].std() * 100:.1f} (t {p / q:.1f})" for a, p, q in zip(C, w, s)), flush=True)
print("without it"); C = {a: clip(b, U) for a, b in X.items()}
for h in (1, 5, 10): w, s = multi(list(C.values()), 1, h, U, max(1, h // 4 + 1)); print(f"d{h:2d} " + "  ".join(f"{a} {p * C[a][U].std() * 100:.1f} (t {p / q:.1f})" for a, p, q in zip(C, w, s)), flush=True)
print("horizons, r|dg| with the day's move and ins"); C = {a: clip(G[a], U) for a in ("r|dg|", "day", "ins")}
for a, b in ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 40), (1, 20), (1, 40)): w, s = multi(list(C.values()), a, b, U, max(1, b // 4 + 1)); print(f"d{a}-{b} " + "  ".join(f"{k} {p * C[k][U].std() * 100:.1f} (t {p / q:.1f})" for k, p, q in zip(C, w, s)), flush=True)
