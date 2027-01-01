"""All big off-market prints joined to the stock-day grid, with the day's ordinary price levels. Builds a table once per run."""
import io, contextlib, pathlib
with contextlib.redirect_stdout(io.StringIO()): from openbk import *
from concurrent.futures import ThreadPoolExecutor
HERE = pathlib.Path(__file__).parent; NM = pd.read_parquet(HERE / "names.parquet")
def rd(f):
    d = pd.read_parquet(f); day = pd.Timestamp(f.stem); m = NM[(NM.namedt <= day) & (NM.nameendt >= day)].drop_duplicates("ticker", keep=False).set_index("ticker").permno; d["permno"] = d.sym.map(m); d = d.dropna(subset=["permno"]); d["date"] = day; return d.drop(columns="sym")
def prints():
    F = sorted(pathlib.Path("data/v2/raw/dark").glob("*.parquet")); F = [f for f in F if f.stat().st_size > 500]
    with ThreadPoolExecutor(4) as ex: d = pd.concat(ex.map(rd, F), ignore_index=True)
    d["i"], d["j"] = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); d = d[(d.i >= 0) & (d.j >= 0)].reset_index(drop=True); c = d.c.fillna("").str.ljust(4); d["k"] = np.select([c.str.contains("4"), c.str.contains("[BW]"), c.str.contains("[V7]"), c.str.contains("[ZLGU]"), c.str.contains("P"), c.str.contains("[CNR]")], [2, 1, 3, 4, 5, 6], 7).astype("int8"); d["t"] = np.select([d.sec < 34200, d.sec < 56400, d.sec < 57600], [0, 1, 2], 3).astype("int8"); return d, np.sort(np.unique(d.i))
KN = {1: "average price", 2: "derivatively priced", 3: "contingent", 4: "late or out of order", 5: "prior reference", 6: "odd settlement", 7: "other"}; TN = {0: "before 9:30", 1: "9:30-15:40", 2: "15:40-16:00", 3: "after 16:00"}
def daily(cols):
    o = {c: np.full((T, N), np.nan) for c in cols}
    for y in range(2004, 2013):
        a = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", *cols]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0)
        for c in cols: o[c][i[k], j[k]] = a[c].astype(float).to_numpy()[k]
    return o
ret_ = np.clip((n + dd - np.nanmean(np.where(ok, n + dd, np.nan), 1, keepdims=True)) / sd, -8, 8); cs = np.cumsum(np.nan_to_num(ret_), 0)
def slope(x, a, b, U):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = U.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); q = np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0); A, B = (q * Yy).sum(1), (q ** 2).sum(1); k = B > 0; A, B = A[k], B[k]; w = A.sum() / B.sum(); e = A - w * B; L = b + 4; s = (e ** 2).sum() + 2 * sum((1 - h / (L + 1)) * (e[h:] * e[:-h]).sum() for h in range(1, L + 1)); return w * 100, w * B.sum() / s ** .5
def z(x, q=4, U=None): x = np.where((ok if U is None else U) & np.isfinite(x), x, np.nan); lo, hi = np.nanpercentile(x, [.5, 99.5]); x = np.clip(x, lo, hi); x = x - np.nanmean(x, 1, keepdims=True); return np.nan_to_num(np.clip(x / np.nanstd(x), -q, q)) * (ok if U is None else U)
def line(o): return f"net {s_(o.net):5.2f} / {round(bt.sharpe(o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(), 12), 2):5.2f}  gross {s_(o.gross):5.2f} to {o.to.mean():.2f} by year {[s_(x.net) for _, x in o.groupby(o.index.year)]}"
def grid(d, w): a = np.zeros((T, N)); np.add.at(a, (d.i.to_numpy(), d.j.to_numpy()), np.asarray(w, float)); return a
