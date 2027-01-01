"""Step 0 of INTL_RULES_DRAFT.md: C1 and spring + inertia rerun with split-consistent surprises. US only."""
import hashlib, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import bt, data, ibes, osc, panel, pead, seal, strat_pead as C1, usfix

E, OUT, T = seal.ROOT / "data/v2/edge", seal.ROOT / "reports_heat", pd.Timestamp
s, a, lk = ibes.load("statsumu", 1997, 2024), ibes.load("actu", 1997, 2024), pead.link()
D, X = pd.read_pickle(E / "osc_daily.pkl"), pd.read_pickle(E / "heat_inputs.pkl")
use = D.columns


def split_year(y):  # overlap one prior week so the first day of the year is covered
    d = pd.concat([data.crsp_daily(k, k, ["permno", "date", "prc", "ret"]) for k in (y - 1, y) if k >= 1997])
    d = d[d.permno.isin(use) & (d.date >= f"{y - 1}-12-15")].drop_duplicates(["permno", "date"])
    x = usfix.split_days(d.pivot(index="date", columns="permno", values="prc").abs(), d.pivot(index="date", columns="permno", values="ret"))
    return x[x.index.year == y]


with ThreadPoolExecutor(4) as ex:
    split = pd.concat(list(ex.map(split_year, range(1997, 2025)))).reindex(columns=use).eq(True)
a2 = usfix.drop_split_events(s, a, lk, split)
m = pead.surprises(s, a2, lk)

# leak check before any performance number
old = pead.surprises(ibes.load("statsum", 1997, 2024), a, lk)
tab = {}
for n, d in (("old", old), ("fixed", m)):
    d = d[d.permno.isin(use)]; con = d.value - d.surp; ok = (con.abs() > .02) & (con * d.value > 0); r = (d.value / con)[ok]
    tab[n] = dict(events=len(d), ratio_ge_1_9=(r >= 1.9).mean(), ratio_le_055=(r <= .55).mean(), median=r.median())
fut = split.iloc[::-1].rolling(756, min_periods=1).sum().iloc[::-1].gt(0)  # any split in the next 3 years
for n, d in (("old", old), ("fixed", m)):
    d = d[d.permno.isin(use) & (d.kd < "2021-12-01")]
    i, j = fut.index.searchsorted(d.kd, "right"), use.get_indexer(d.permno)
    f = fut.to_numpy()[i, j]
    prc = X["prc"].reindex(columns=use).to_numpy()[np.maximum(X["prc"].index.searchsorted(d.kd) - 1, 0), j]
    rk = (d.surp / prc).groupby(d.kd.dt.to_period("Q")).rank(pct=True)
    tab[n].update(top_fifth_if_future_split=(rk[f] > .8).mean(), bottom_fifth_if_future_split=(rk[f] <= .2).mean(), top_fifth_otherwise=(rk[~f] > .8).mean())
print("dropped split events:", len(a) - len(a2)); print(pd.DataFrame(tab).round(3).to_string())
for t in ("AAPL", "NVDA", "GE"):
    p = lk[(lk.ticker == t)].permno; x = m[m.permno.isin(p) & (m.pends.dt.year == 2012)]
    print(t, [(round(v, 2), round(v - u, 2)) for v, u in zip(x.value, x.surp)])
assert tab["fixed"]["ratio_ge_1_9"] < .10, "still looks split-contaminated: stop"

b1, b2, b3 = T("2012-12-31"), T("2013-01-01"), T("2024-12-31")


def weekly(end, par=None):
    d = D[D.index <= end]; x = {k: v[v.index <= end] for k, v in X.items()}
    wk = osc.week_ends(d.index); Z = osc.state(d, x, m[m.kd <= end], wk); R, F = osc.weekly_returns(d, wk), osc.factors_weekly(wk)
    lo = T("1998-01-01") if par is None else b2
    if par is None:
        par = osc.fit(Z, R, lo, end)[0]
    S = osc.scores(Z, par); rows = {}
    rows["drift_wk"], base = osc.perf(S["BASE"], Z, R, F, lo, end)
    for bps in (10, 20):
        rows[f"spring_inertia_{bps}bps"] = osc.perf(S["both_undamped"], Z, R, F, lo, end, bps)[0]
    rows["drift_wk_20bps"] = osc.perf(S["BASE"], Z, R, F, lo, end, 20)[0]
    rows["spring_inertia_10bps"]["t_over_drift"] = osc.perf(S["both_undamped"], Z, R, F, lo, end, base=base)[0]["t"]
    return par, rows


par, cal = weekly(b1)
_, tst = weekly(b3, par)
w, R = C1.book(panel.load("late"), s, a2)
c1 = {n: C1.performance(w, R, *d)[0] for n, d in {"1998-2012": ("1998-01-01", "2012-12-31"), "2013-2024": ("2013-01-01", "2024-12-31"), "1998-2024": ("1998-01-01", "2024-12-31")}.items()}
print("weights", {k: round(v["flat"], 5) for k, v in par.items()})
print("1998-2012\n", pd.DataFrame(cal).T.round(3).to_string()); print("2013-2024\n", pd.DataFrame(tst).T.round(3).to_string())
print("C1 monthly\n", pd.DataFrame(c1).T[["sr_gross", "sr_net", "ann_net", "alpha_ann", "alpha_t", "turnover"]].astype(float).round(3).to_string())
g = tst["spring_inertia_10bps"]; ok = bool(g["sr_net"] >= .5 and g["t"] >= 2); print("GATE", "PASS" if ok else "FAIL")
json.dump(par, open(OUT / "osc_params_fixed.json", "w"), indent=1)
fs = ["reports_heat/INTL_RULES_DRAFT.md", "src/netspec/edge/usfix.py", "src/netspec/edge/osc.py", "scripts/heat/us_fix_run.py"]
with open(OUT / "trials.jsonl", "a") as fh:
    fh.write(json.dumps({"commit": bt.commit(), "mode": "us_fix", "sha256": {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in fs},
                         "leak": tab, "params": par, "cal": cal, "test": tst, "c1": c1, "gate": ok}, default=float) + "\n")
