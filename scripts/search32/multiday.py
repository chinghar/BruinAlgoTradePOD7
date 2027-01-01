"""Cloud of all trades over many days: centre of count against centre of mass. Within-day and between-day parts. Traded at the same close (peek still in). 2005-2012."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from openbk import *
V = {k: np.full((T, N), np.nan) for k in ("nt", "v", "av", "vw")}
for y in range(2004, 2013):
    a = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", "avg_price_m", "vw_price_m", "total_n_trades_m", "total_vol_m", "cprc"]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0); a, i, j = a[k], i[k], j[k]; f = lambda c: a[c].astype(float).to_numpy(); V["nt"][i, j], V["v"][i, j] = f("total_n_trades_m"), f("total_vol_m"); V["av"][i, j], V["vw"][i, j] = np.log(f("avg_price_m") / f("cprc")), np.log(f("vw_price_m") / f("cprc"))
good = np.isfinite(V["av"]) & np.isfinite(V["vw"]) & (np.abs(V["av"]) < .5) & (np.abs(V["vw"]) < .5); idx = np.cumsum(np.nan_to_num(np.clip(n + dd, -.5, .5)), 0); ca, cv = np.where(good, V["av"], 0) + idx, np.where(good, V["vw"], 0) + idx; nt, v = np.where(good, V["nt"], 0), np.where(good, V["v"], 0)
dv = np.where(good, V["v"] * np.exp(np.log(np.where(px > 0, px, np.nan))), 0)                                     # mass in dollars, safe against splits
def ew(x, hl): a = .5 ** (1 / hl); o = np.zeros_like(x); [o.__setitem__(t, a * (o[t - 1] if t else 0) + x[t]) for t in range(len(x))]; return o
def zs(x, c=4): z = x - np.nanmean(np.where(ok, x, np.nan), 1, keepdims=True); return np.nan_to_num(np.clip(z / np.nanstd(z[ok]), -c, c)) * ok
s_ok = np.where(np.isfinite(sd), sd, np.nan)
if __name__ == "__main__":
    for hl in (1, 3, 5, 10, 20, 40):
        Ln, Lv = ew(nt, hl), ew(dv, hl); full = (ew(nt * ca, hl) / Ln - ew(dv * cv, hl) / Lv) / s_ok; wi = (ew(nt * ca, hl) / Ln - ew(nt * cv, hl) / Ln) / s_ok; be = (ew(nt * cv, hl) / Ln - ew(dv * cv, hl) / Lv) / s_ok; mass = Lv / np.where(ew(np.where(np.isfinite(av), av, 0), hl) > 0, ew(np.where(np.isfinite(av), av, 0), hl), np.nan)
        for lab, z in (("whole cloud", full), ("inside days", wi), ("between days", be)): z = zs(np.clip(z, -3, 3)); rep(f"half-life {hl}: {lab}", trade(target(z), "close"))
        rep(f"half-life {hl}: whole cloud x mass", trade(target(zs(np.clip(full, -3, 3) * np.clip(np.nan_to_num(mass, nan=1), 0, 5))), "close"))
