"""Cut-data panels: ten-minute-bin measures on the same stock-day grid as tbase."""
import io, contextlib, pathlib
with contextlib.redirect_stdout(io.StringIO()): from openbk import *
HERE = pathlib.Path(__file__).parent
def load(cut=37):
    d = pd.read_parquet(HERE / f"feat{cut}.parquet"); nm = pd.read_parquet(HERE / "names.parquet"); d = d[d.dol > 5e6].merge(nm[["permno", "namedt", "nameendt", "ticker"]], left_on="sym", right_on="ticker"); d = d[(d.date >= d.namedt) & (d.date <= d.nameendt)].drop_duplicates(["date", "permno"], keep=False)
    i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k], i[k], j[k]; F = {}
    for c in d.columns:
        if c in ("date", "sym", "permno", "namedt", "nameendt", "ticker"): continue
        a = np.full((T, N), np.nan); a[i, j] = d[c].to_numpy(float); F[c] = a
    return F, np.sort(np.unique(i))
def z(x, q=4): x = np.where(ok & np.isfinite(x), x, np.nan); lo, hi = np.nanpercentile(x, [.5, 99.5]); x = np.clip(x, lo, hi); x = x - np.nanmean(x, 1, keepdims=True); return np.nan_to_num(np.clip(x / np.nanstd(x), -q, q)) * ok
def line(o): return f"net {s_(o.net):5.2f} / {round(bt.sharpe(o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(), 12), 2):5.2f}  gross {s_(o.gross):5.2f} to {o.to.mean():.2f} by year {[s_(x.net) for _, x in o.groupby(o.index.year)]}"
