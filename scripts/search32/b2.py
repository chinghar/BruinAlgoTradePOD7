"""Slopes of later returns on each measure taken up to 15:40, for the days pulled so far. Percent of a daily sd per one sd of the measure."""
import sys
from bpan import *
def loadi(cut=37):
    d = pd.read_parquet(HERE / f"ind{cut}.parquet"); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k], i[k], j[k]; G = {}
    for c in d.columns[2:]: a = np.full((T, N), np.nan); a[i, j] = d[c].to_numpy(float); G[c] = a
    return G, np.sort(np.unique(i))
ret_ = np.clip((n + dd - np.nanmean(np.where(ok, n + dd, np.nan), 1, keepdims=True)) / sd, -8, 8); cs = np.cumsum(np.nan_to_num(ret_), 0)
def slope(x, a, b, U):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = U.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); q = np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0); A, B = (q * Yy).sum(1), (q ** 2).sum(1); k = B > 0; A, B = A[k], B[k]; w = A.sum() / B.sum(); e = A - w * B; L = b + 4; s = (e ** 2).sum() + 2 * sum((1 - h / (L + 1)) * (e[h:] * e[:-h]).sum() for h in range(1, L + 1)); return w * 100, w * B.sum() / s ** .5
def scan(M, U, H=((1, 1), (2, 5), (6, 10), (1, 10))):
    for k, x in M.items(): print(f"{k:10s}", "  ".join(f"d{a}-{b}: {'%6.2f (%5.1f)' % slope(x, a, b, U & (x != 0))}" for a, b in H), flush=True)
if __name__ == "__main__":
    F, days = load(37); G, _ = loadi(37); U = ok & np.isfinite(F["D"]) & np.isfinite(G["Di"]); U[~np.isin(np.arange(T), days)] = False; print("days", len(days))
    M = {k: z(F[k] / sd) for k in ("D", "Dw", "Db", "Ds", "Df", "Dt")}; M["last-vwap"] = z(np.log(F["last"] / F["vwap"]) / sd); M["mte"], M["mter"], M["cpv"], M["cpn"] = -z(F["mte"]), -z(F["mter"]), z(F["cpv"]), z(F["cpn"]); M.update({k: z(G[k] / sd) for k in G if k not in ("n", "v", "dol", "k2i", "cors")}); M["cors"] = z(G["cors"]); V = arms(); M["D1 full day"], M["D3 full day"] = z(V["D1"] / sd), z(V["D3"] / sd); scan(M, U)
    o = np.stack([M[k][U] for k in ("D", "Di", "Dcap", "Droot", "covs", "cors", "mte", "hl_n", "hl_v", "hl_s", "last_i")]); print(pd.DataFrame(np.corrcoef(o), ["D", "Di", "Dcap", "Droot", "covs", "cors", "mte", "hl_n", "hl_v", "hl_s", "last_i"]).round(2).to_string(header=False))
