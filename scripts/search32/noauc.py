"""Arm without the opening and closing auction prints, and entry one day later at the close. 2005-2012."""
import io, contextlib
from tbase import *
with contextlib.redirect_stdout(io.StringIO()): from ang import book2, decay, r
E_ = np.nan_to_num(np.asarray(g.exposures(P), float)); V = {k: np.full((T, N), np.nan) for k in ("D0", "D1", "D2", "D3", "ca")}
for y in range(2004, 2013):
    a = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", "avg_price_m", "vw_price_m", "total_n_trades_m", "total_dollar_m", "total_vol_m", "oprc", "osize", "cprc", "csize"]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0); a, i, j = a[k], i[k], j[k]; f = {c: a[c].astype(float).to_numpy() for c in a.columns if c not in ("date", "permno")}
    nt, v = f["total_n_trades_m"], f["total_vol_m"]; vw = f["vw_price_m"]; av_ = f["avg_price_m"]; wv = lambda o, c: (vw * v - o * f["oprc"] * f["osize"] - c * f["cprc"] * f["csize"]) / (v - o * f["osize"] - c * f["csize"]); wa = lambda o, c: (av_ * nt - o * f["oprc"] - c * f["cprc"]) / (nt - o - c)
    for q, (o, c) in {"D0": (0, 0), "D1": (1, 0), "D2": (0, 1), "D3": (1, 1)}.items(): V[q][i, j] = np.log(wa(o, c) / wv(o, c))
    V["ca"][i, j] = f["csize"] / v
def arm(x): z = np.clip(x / sd, -1.5, 1.5); z = z - np.nanmean(np.where(ok, z, np.nan), 1, keepdims=True); return np.nan_to_num(np.clip(z / np.nanstd(z[ok]), -4, 4)) * ok
print("median closing-auction share of volume", round(float(np.nanmedian(V["ca"])), 3)); Z = {k: arm(V[k]) for k in ("D0", "D1", "D2", "D3")}; print("correlation with full version", {k: round(float(np.corrcoef(Z["D0"][ok], Z[k][ok])[0, 1]), 2) for k in Z})
for k, lab in (("D0", "all prints"), ("D1", "without the opening auction"), ("D2", "without the closing auction"), ("D3", "without both auctions")):
    L_ = decay(Z[k] * r, 10); rep(lab, book2(L_, band=.25, neut=E_)); rep("   entered one day later", book2(L_, band=.25, neut=E_, lag=1)); rep("   entered one day later, half-life 20", book2(decay(Z[k] * r, 20), band=.25, neut=E_, lag=1))
