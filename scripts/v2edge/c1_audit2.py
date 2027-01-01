"""AUDIT 2 of run 1 (diagnostics only): first months of the window, and 60-day event-time drift for the traded universe."""
import json
import numpy as np, pandas as pd
from netspec.edge import seal, panel, ibes, pead, stocks, bt, data, strat_pead as C

out = {}
with seal.audit_run(1, "rule-6 audit: 1984Q4 months, 60-day drift"):
    st, ac = ibes.load("statsum", 1973, 1996), ibes.load("actu", 1973, 1996)
    p = panel.load("sealed")
    w, R = C.book(p, st, ac)
    o = bt.run(w, R, C.BPS)
    seg = o.loc["1984-09-30":"1985-06-30"]
    out["first_months"] = {str(k.date()): {"gross": round(v["gross"], 4), "n_long": int((w.loc[w.index[w.index.get_loc(k) - 1]] > 0).sum()),
                                           "n_short": int((w.loc[w.index[w.index.get_loc(k) - 1]] < 0).sum())} for k, v in seg.iterrows()}
    k = pd.Timestamp("1984-10-31")
    wk = w.loc[k]
    c = (wk * R.shift(-1).loc[k]).sort_values()
    out["nov84_top_contrib"] = c.tail(5).round(4).to_dict() | c.head(5).round(4).to_dict()
    # event-time drift for traded universe (NYSE median+, price>=5), monthly-quintile of SUE, days 2..60 after kd
    m = pead.surprises(st, ac, pead.link())
    p2 = p.copy(); p2["pct"] = stocks.nyse_pct(p2)
    big = p2[(p2.pct >= 0.5) & (p2.prc >= 5)][["permno", "month", "prc"]]
    m["month"] = m["kd"] + pd.offsets.MonthEnd(0)
    m = m.merge(big, on=["permno", "month"])
    m["sue"] = m["surp"] / m["prc"]
    m = m[(m.kd >= "1985-01-01") & (m.kd <= "1996-09-30")]
    m["q"] = m.groupby("month")["sue"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    d = pd.concat([data.crsp_daily(y, y, cols=["permno", "date", "ret"]) for y in range(1985, 1997)])
    D = d.pivot_table(index="date", columns="permno", values="ret")
    ab = D.sub(D.mean(1), axis=0).fillna(0)
    cum = np.log1p(ab).cumsum()
    pos = np.searchsorted(cum.index.values, m["kd"].values.astype("datetime64[ns]"))
    ci = m["permno"].map({c_: i for i, c_ in enumerate(cum.columns)}).values
    ok = ~pd.isna(ci)
    m, pos, ci = m[ok], pos[ok], ci[ok].astype(int)
    Cv = cum.values
    def car(a_, b_):
        i0, i1 = np.minimum(pos + a_, len(cum) - 1), np.minimum(pos + b_, len(cum) - 1)
        return Cv[i1, ci] - Cv[i0, ci]
    for a_, b_ in [(1, 5), (1, 21), (1, 42), (1, 63)]:
        v = car(a_, b_)
        out[f"car_d{a_+1}_{b_}"] = {"top": round(float(np.nanmean(v[m.q.values == 4])) * 1e4, 1), "bot": round(float(np.nanmean(v[m.q.values == 0])) * 1e4, 1)}
    out["n_events"] = int(len(m))
(seal.ROOT / "reports_v2" / "confirm_1_audit2.json").write_text(json.dumps(out, indent=1, default=float))
bt.log({"id": "AUDIT1b", "family": "confirmation audit", "desc": "rule-6 audit 2 of CONFIRM1 (diagnostics only)", **out})
print(json.dumps(out, indent=1, default=float))
