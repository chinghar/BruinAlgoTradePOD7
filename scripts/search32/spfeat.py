"""Stock-day measures from the trade-size spectrum. Everything named *_c uses trades before 15:40 only; *_f uses trades to 16:00."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
RAW = Path("data/v2/raw/spec"); HERE = Path(__file__).parent; NM = pd.read_parquet(HERE / "names.parquet"); K = 8; NB = 6
def feats(f):
    day = pd.Timestamp(f.stem); m = NM[(NM.namedt <= day) & (NM.nameendt >= day)].drop_duplicates("ticker", keep=False).set_index("ticker").permno; d = pd.read_parquet(f); d["permno"] = d.sym.astype(str).map(m); d = d.dropna(subset=["permno"]); s, ids = pd.factorize(d.permno.astype(int)); S = len(ids); A = {c: np.zeros((S, K, NB)) for c in ("n", "v", "p", "vw")}
    for c in A: A[c][s, d.c.to_numpy(), d.b.to_numpy()] = d[c].to_numpy(float)
    n, v, p, w = A["n"], A["v"], A["p"], A["vw"]; o = dict(permno=ids); sz = np.where(n > 0, v / np.maximum(n, 1), 1)
    for tag, e in (("c", 5), ("f", 6)):
        N_, V_ = n[:, :, :e].sum((1, 2)), v[:, :, :e].sum((1, 2)); P_ = (n * p)[:, :, :e].sum((1, 2)) / N_; W_ = (v * w)[:, :, :e].sum((1, 2)) / V_; x = np.where(n > 0, np.log(np.where(n > 0, p, 1) / P_[:, None, None]), 0)[:, :, :e]; y = np.where(n > 0, np.log(np.where(n > 0, w, 1) / P_[:, None, None]), 0)[:, :, :e]; nn, vv, ss = n[:, :, :e], v[:, :, :e], sz[:, :, :e]
        o["n_" + tag], o["v_" + tag], o["P_" + tag], o["W_" + tag] = N_, V_, P_, W_; o["D_" + tag] = np.log(P_ / W_); L = np.log(ss); Lb = (nn * L).sum((1, 2)) / N_; o["Dlog_" + tag] = -(nn * (L - Lb[:, None, None]) * x).sum((1, 2)) / N_; r = np.sqrt(ss); o["Droot_" + tag] = -(nn * r * y).sum((1, 2)) / (nn * r).sum((1, 2)); q = np.minimum(ss, 2000); o["Dcap_" + tag] = -(nn * q * y).sum((1, 2)) / (nn * q).sum((1, 2))
        for k in range(K): vk = vv[:, k].sum(1); o[f"T{k}_{tag}"] = np.where(vk > 0, -(vv[:, k] * y[:, k]).sum(1) / V_, 0); o[f"x{k}_{tag}"] = np.where(vk > 0, -(vv[:, k] * y[:, k]).sum(1) / np.maximum(vk, 1), np.nan); o[f"f{k}_{tag}"] = vk / V_
        for b in range(e): o[f"B{b}_{tag}"] = (nn[:, :, b] / N_[:, None] * x[:, :, b] - vv[:, :, b] / V_[:, None] * y[:, :, b]).sum(1)
        pb = np.where(n.sum(1) > 0, (n * p).sum(1) / np.maximum(n.sum(1), 1), np.nan)[:, :e]; vb, nb = vv.sum(1), nn.sum(1); o["Dtime_" + tag] = np.nansum((nb / N_[:, None] - vb / V_[:, None]) * np.log(pb / P_[:, None]), 1); o["last_" + tag] = pd.DataFrame(pb).ffill(axis=1).iloc[:, -1].to_numpy()
    o = pd.DataFrame(o); o.insert(0, "date", day); return o.astype({c: "float32" for c in o.columns if c not in ("date", "permno")})
if __name__ == "__main__":
    F = [f for f in sorted(RAW.glob("*.parquet")) if f.stat().st_size > 1000]
    with ProcessPoolExecutor(3) as ex: o = pd.concat(ex.map(feats, F, chunksize=8), ignore_index=True)
    o.to_parquet(HERE / "spfeat.parquet"); print(len(F), "days", len(o), "rows", [c for c in o.columns if c.endswith("_c")][:12])
