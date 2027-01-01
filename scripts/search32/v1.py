"""Independent rebuild of random straddles of the panel from raw quotes and raw CRSP rows (no shared code), plus counts of stocks that stop trading inside the window and of dividends."""
import numpy as np, pandas as pd, math, pathlib
H = pathlib.Path(__file__).parent; Z = pd.read_parquet(H / "qp_1997_2012.parquet"); R = Z.sample(400, random_state=7); lk = pd.read_parquet("data/v2/raw/vol/link.parquet"); C = {y: pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "prc", "ret", "vol"]) for y in range(1998, 2013)}
N = lambda x: .5 * (1 + math.erf(x / 2 ** .5)); bad = []; out = []
for r in R.itertuples():
    d, f = pd.Timestamp(r.date), pd.Timestamp(r.fri); q = pd.read_parquet(f"data/v2/raw/quake/{d:%Y%m%d}.parquet"); s = lk[(lk.permno == r.permno) & (lk.sdate <= d) & (lk.edate >= d)]; c = pd.concat([C[y] for y in {d.year, f.year}]); c = c[(c.permno == r.permno) & (c.date >= d) & (c.date <= f)].drop_duplicates("date").sort_values("date"); S0 = abs(c.prc.iloc[0]); q = q[q.secid.isin(s.secid)]; a = q[q.cp == "C"].merge(q[q.cp == "P"], on=["secid", "k"], suffixes=("", "p")); a = a[(np.log(a.k / S0)).abs() < .05]; a = a.iloc[(np.log(a.k / S0)).abs().argsort()].iloc[0]; mid = (a.bid + a.ask + a.bidp + a.askp) / 2; iv = (a.iv + a.ivp) / 2
    # cash flows: pay mid, each close hold -delta shares, carry dividends; prices adjusted back to entry-day shares with total return less price return
    P = c.prc.abs().to_numpy(); ret = c.ret.fillna(0).to_numpy(); dates = c.date.to_list(); S, fac, cash = P[0], 1., -mid; h = 0.
    for i in range(len(P)):
        if i: 
            pr = P[i] / P[i - 1] - 1; split = abs(math.log1p(ret[i]) - math.log1p(pr)) >= .1; x = ret[i] if split else pr; dv = S * (ret[i] - x); S = S * (1 + x); cash += h * dv
        T = (f - dates[i]).days / 365 if dates[i] < f else 0; last = i == len(P) - 1
        if last: new = 0.
        else: s_ = iv * (max((dates[-1] - dates[i]).days, 1e-9) / 365) ** .5; new = -(2 * N(math.log(S / a.k) / s_ + s_ / 2) - 1)
        cash -= (new - h) * S; h = new
    y = (cash + abs(S - a.k)) / mid - 0; out.append((r.y, y, r.hs, ((a.ask - a.bid) + (a.askp - a.bidp)) / 2 / mid))
o = np.array(out); print("rebuilt", len(o), "largest gap in return", np.abs(o[:, 0] - o[:, 1]).max().round(5), "median", np.median(np.abs(o[:, 0] - o[:, 1])).round(7), "largest gap in spread", np.abs(o[:, 2] - o[:, 3]).max().round(6), "n above .002:", (np.abs(o[:, 0] - o[:, 1]) > .002).sum())
last = pd.concat([c.groupby("permno").date.max() for c in C.values()]).groupby(level=0).max(); q = Z[["permno", "fri", "date", "y", "t"]].copy(); q["last"] = q.permno.map(last); g = q[(q["last"] < q.fri - pd.Timedelta(days=1)) & (q.fri < "2012-12-15")]; print("straddles whose stock stops trading before expiry: %d of %d (%.3f%%), mean return %.3f, permnos %d" % (len(g), len(q), 100 * len(g) / len(q), g.y.mean(), g.permno.nunique()))
import pyarrow.parquet as pq; print(pq.ParquetFile("data/v2/raw/vol/iv_2005.parquet").schema.names); print(pd.read_parquet("data/v2/raw/vol/iv_2005.parquet").head(3).to_string())
