"""What is the right law for the arm: divide by what, multiply by what? Books from daily files, 2005-2012."""
import io, contextlib, openbk
with contextlib.redirect_stdout(io.StringIO()): from openbk import *
V = arms(); raw = V["D1"]; F = {k: np.full((T, N), np.nan) for k in ("price_high_m", "price_low_m", "ivol_t", "total_n_trades_m")}
for y in range(2004, 2013):
    a = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", *F]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0)
    for c in F: F[c][i[k], j[k]] = a[c].astype(float).to_numpy()[k]
rng = np.log(F["price_high_m"] / F["price_low_m"]); rng = np.where(rng > 0, rng, np.nan); roll = lambda x, w=60: pd.DataFrame(x).rolling(w, min_periods=w // 2).std().shift().to_numpy(); own = roll(np.clip(raw / sd, -1.5, 1.5)); lr = np.log(np.clip(rel, .2, 10))
def z(x, q=4): x = np.where(ok & np.isfinite(x), x, np.nan); lo, hi = np.nanpercentile(x, [.5, 99.5]); x = np.clip(x, lo, hi); x = x - np.nanmean(x, 1, keepdims=True); return np.nan_to_num(np.clip(x / np.nanstd(x), -q, q)) * ok
line = lambda o: f"net {s_(o.net):5.2f} / {round(bt.sharpe(o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(), 12), 2):5.2f}  gross {s_(o.gross):4.2f} to {o.to.mean():.2f} by year {[s_(x.net) for _, x in o.groupby(o.index.year)]}"
if __name__ == "__main__":
    A = {"arm / daily sd": raw / sd, "arm / own usual arm": raw / sd / own, "arm / today's range": raw / rng, "arm / range squared": raw / rng ** 2 * sd, "arm / (sd x range)": raw / np.sqrt(sd * rng), "arm unscaled": raw, "arm x range": raw * rng}
    for k, x in A.items():
        for p in (0, .5, 1): print(f"{k:24s} x relative volume^{p:<3}", line(trade(target(decay(z(x) * np.nan_to_num(r, nan=1) ** p, 10)), "close")), flush=True)
