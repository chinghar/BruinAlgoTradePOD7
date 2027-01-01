"""The law beyond one day: arms between days (crowd centre against centre of mass over w days, minus the arms inside days). Wider universe, daily files, 2005-2012."""
from wide import *
from w3 import multi, clip
I = {c: np.full((T, N), np.nan) for c in ("avg_price_m", "vw_price_m", "total_n_trades_m", "total_vol_m")}
for y in range(Y0, Y1 + 1):
    a = pd.concat([pd.read_parquet(f"{RAW}/micro/{p}{y}.parquet", columns=["date", "permno", *I]) for p in ("", "s")]).drop_duplicates(["date", "permno"]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0)
    for c in I: I[c][i[k], j[k]] = a[c].astype(float).to_numpy()[k]
base = np.cumsum(np.log1p(np.clip(R, -.6, 2)), 0); good = np.isfinite(I["avg_price_m"]) & (px > 0) & (np.abs(np.log(I["avg_price_m"] / px)) < .3); la = np.where(good, base + np.log(np.where(good, I["avg_price_m"] / px, 1)), 0); lv = np.where(good, base + np.log(np.where(good, I["vw_price_m"] / px, 1)), 0); nt, vv = np.where(good, I["total_n_trades_m"], 0), np.where(good, I["total_vol_m"], 0)
rs = lambda a, w: np.cumsum(a, 0) - np.vstack([np.zeros((w, N)), np.cumsum(a, 0)[:-w]])
def between(w, count=True):
    wt = nt if count else good * 1.; pc = rs(la * wt, w) / np.maximum(rs(wt, w), 1e-9); pm = rs(lv * vv, w) / np.maximum(rs(vv, w), 1e-9); ins = rs((la - lv) * vv, w) / np.maximum(rs(vv, w), 1e-9); return pc - pm - ins, pm - base
if __name__ == "__main__":
    U = ok & (yr >= 2005)[:, None] & np.isfinite(V["D1"]); day = clip(V["D1"], U); H = (1, 5, 10, 20, 40)
    for w in (2, 5, 10, 20, 60):
        for lab, c in (("crowd", True), ("clock", False)):
            B, pull = between(w, c); b_ = clip(B, U); p_ = clip(pull, U); print(f"between days, w {w:2d}, {lab} std {b_[U].std():.3f}", "  ".join((lambda q, s: "d%d %.3f±%.3f (%5.2f)" % (h, q[0], s[0], q[0] * b_[U].std() * 100))(*multi([b_, p_, day], 1, h, U, h + 20)) for h in H), flush=True)
