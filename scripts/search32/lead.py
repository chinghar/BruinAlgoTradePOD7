"""Cause or response? arm = sum over the day of (return at s) x (share of volume done before s - share of trades done before s). Split by whether the mass came before the move (push) or after it (catch), and by the sign of the move. Ten-minute and half-hour bins, days on disk."""
from w3 import *
def load():
    P_ = []
    for fo in ("bins", "spec"):
        for f in sorted(pathlib.Path(f"data/v2/raw/{fo}").glob("*.parquet")):
            d = rd(f)
            if fo == "spec": g = d.assign(a=d.n * d.p, w=d.v * d.vw).groupby(["permno", "b"])[["n", "v", "a", "w"]].sum().reset_index(); g["p"], g["pv"] = g.a / g.n, g.w / g.v
            else: g = d[["permno", "b", "n", "p", "v", "pv"]]
            g = g[(g.n > 0) & (g.v > 0) & (g.p > 0)].sort_values(["permno", "b"]); k = g.groupby("permno"); q = pd.DataFrame({"permno": g.permno, "lp": np.log(g.p), "fn": k.n.cumsum() / k.n.transform("sum"), "fv": k.v.cumsum() / k.v.transform("sum"), "ins": g.v * np.log(g.p / g.pv), "v": g.v}); q["r"] = q.groupby("permno").lp.shift(-1) - q.lp; q["r"] = q.r.fillna(0); q["g"] = q.fv - q.fn
            x = q.r * q.g; z = pd.DataFrame({"permno": q.permno, "push_up": x * ((q.g > 0) & (q.r > 0)), "push_dn": x * ((q.g > 0) & (q.r < 0)), "catch_dn": x * ((q.g < 0) & (q.r < 0)), "catch_up": x * ((q.g < 0) & (q.r > 0)), "ins": q.ins}).groupby("permno").sum(); z["ins"] /= q.groupby("permno").v.sum(); z["day"] = q.groupby("permno").r.sum(); z["date"] = pd.Timestamp(f.stem); z["src"] = fo; P_.append(z.reset_index())
    return pd.concat(P_).drop_duplicates(["date", "permno"])
if __name__ == "__main__":
    d = load(); d["i"], d["j"] = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); d = d[(d.i >= 0) & (d.j >= 0)]; G = {}
    for c in ("push_up", "push_dn", "catch_dn", "catch_up", "ins", "day"): a = np.full((T, N), np.nan); a[d.i, d.j] = d[c].to_numpy(float); G[c] = a
    days = np.unique(d.i); U = ok & np.isfinite(G["ins"]) & np.isfinite(sd); print("days", len(days), dict(pd.Series(yr[days]).value_counts().sort_index()), "stock-days", int(U.sum())); G["push"] = G["push_up"] + G["push_dn"]; G["catch"] = G["catch_dn"] + G["catch_up"]; G["arm"] = G["push"] + G["catch"]; G["after_up"], G["after_dn"] = G["push_up"] + G["catch_up"], G["push_dn"] + G["catch_dn"]; C = {k: clip(x, U) for k, x in G.items()}
    for h in (1, 5, 10):
        for ks in (("arm",), ("push", "catch"), ("push_up", "push_dn", "catch_dn", "catch_up"), ("arm", "ins", "day"), ("push", "catch", "ins", "day")): w, s = multi([C[k] for k in ks], 1, h, U, max(1, h // 4 + 1)); print(f"to day {h:2d}  " + "  ".join(f"{k} {a:.2f}±{b:.2f} (t {a / b:.1f}, {a * C[k][U].std() * 100:.2f})" for k, a, b in zip(ks, w, s)), flush=True)
