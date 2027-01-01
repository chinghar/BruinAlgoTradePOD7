"""Range heat: usual daily high-low range and usual overnight gap, earnings days left out, for the names of the straddle panel; known at the close before the entry day."""
import sys, time, pathlib, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src"); import numpy as np, pandas as pd
H = pathlib.Path(__file__).parent; ro = lambda x, n, k: pd.DataFrame(x).rolling(n, min_periods=k).mean().to_numpy("float32")
def build(y0, y1, panel):
    t0 = time.time(); Z = pd.read_parquet(panel, columns=["t", "permno", "date"]); names = np.sort(Z.permno.unique()); D = pd.DatetimeIndex(sorted(pd.concat([pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["date"]) for y in range(y0, y1 + 1)]).date.unique())); A = {c: np.full((len(D), len(names)), np.nan, "float32") for c in ("hi", "lo", "op", "prc", "ret")}
    for f in sorted(pathlib.Path("data/v2/raw/range").glob("*.parquet")):
        if not y0 <= int(f.stem[:4]) <= y1: continue
        d = pd.read_parquet(f); d = d[d.permno.isin(names)]; i, j = D.get_indexer(d.date), np.searchsorted(names, d.permno)
        for c in ("hi", "lo", "op", "prc"): A[c][i, j] = d[c]
    for y in range(y0, y1 + 1): d = pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "ret"]); d = d[d.permno.isin(names)]; A["ret"][D.get_indexer(d.date), np.searchsorted(names, d.permno)] = d.ret
    a = pd.read_parquet("data/v2/raw/ibes/actu_1997_2024.parquet", columns=["ticker", "anndats", "anntims"]); a = a[a.anndats <= D[-1]]; il = pd.read_parquet("data/v2/raw/ibes/ibcrsphist.parquet"); m = a.merge(il[il.score <= 2], on="ticker"); m = m[(m.anndats >= m.sdate) & (m.anndats <= m.edate) & m.permno.isin(names) & (m.anndats >= D[0])].drop_duplicates(["permno", "anndats"]); i = D.searchsorted(m.anndats); late = (pd.to_timedelta(m.anntims.astype(str), errors="coerce") >= pd.Timedelta("16:00:00")).to_numpy(); i = np.where(late & (D[np.minimum(i, len(D) - 1)] == m.anndats.to_numpy()), i + 1, i); k = i < len(D); Q = np.zeros(A["hi"].shape, bool); Q[i[k], np.searchsorted(names, m.permno)[k]] = True; Q[1:] |= Q[:-1].copy()
    real = (A["prc"] > 0) & (A["lo"] > 0) & (A["hi"] >= A["lo"]); rg = np.where(real & ~Q, np.log(np.maximum(A["hi"], 1e-3) / np.maximum(A["lo"], 1e-3)), np.nan) / 1.596; cl = np.abs(A["prc"]); day = np.where(A["op"] > 0, np.log(cl / np.maximum(A["op"], 1e-3)), np.nan); gap = np.where(~Q, np.abs(np.clip(np.log1p(A["ret"]) - day, -.5, .5)), np.nan) * (np.pi / 2) ** .5
    i, j = Z.t.to_numpy() - 1, np.searchsorted(names, Z.permno); assert (D[Z.t.to_numpy()] == pd.DatetimeIndex(Z.date)).all(); O = {}
    for lab, x in (("r", rg), ("g", gap)):
        for n, k in ((5, 3), (21, 10), (63, 30), (252, 120)):
            if lab == "g" and n == 5: continue
            O[f"{lab}{n}"] = np.log(np.maximum(ro(x, n, k) * 252 ** .5, .005))[i, j].astype("float32")
    rq = np.where(real, np.log(np.maximum(A["hi"], 1e-3) / np.maximum(A["lo"], 1e-3)), np.nan) / 1.596; O["r1"] = np.log(np.maximum(rq * 252 ** .5, .005))[i, j].astype("float32"); O = pd.DataFrame(O); O.to_parquet(str(panel).replace("qp_", "hl_")); print(O.shape, O.isna().mean().round(3).to_dict(), round(time.time() - t0)); return O
if __name__ == "__main__": build(1997, 2012, H / "qp_1997_2012.parquet")
