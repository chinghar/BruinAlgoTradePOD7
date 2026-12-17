"""AUDIT of confirmation run 1 (gross SR 2.03 > 2). Diagnostics only; C1 is unchanged and is not re-tested.
1) I/B/E/S date quality in 1984-96: actdats - anndats, missing times. 2) Event study on CRSP daily around the
I/B/E/S known date: if dates were early, the price reaction would fall after kd+1 (inside our holding period).
3) Timing sensitivity of the same book: info lag 5 bdays; skip a month. 4) Per-year net returns and leg counts."""
import json
import numpy as np, pandas as pd
from netspec.edge import seal, panel, ibes, pead, stocks, bt, data, strat_pead as C

out = {}
with seal.audit_run(1, "rule-6 audit of gross SR 2.03"):
    st, ac = ibes.load("statsum", 1973, 1996), ibes.load("actu", 1973, 1996)
    a = ac.dropna(subset=["value"])
    a = a[(a.anndats >= "1984-01-01")]
    lag = (a.actdats - a.anndats).dt.days
    out["ibes_dates"] = {"n": len(a), "actdats_missing": float(a.actdats.isna().mean()), "lag_q": lag.quantile([.1, .5, .9, .99]).to_dict(),
                         "time_missing": float(a.anntims.isna().mean() if a.anntims.dtype == object else 0)}
    p = panel.load("sealed")
    m = pead.surprises(st, ac, pead.link())
    # event study: daily abnormal returns (vs CRSP EW of the same stocks) around kd for top/bottom SUE quintile events
    d = pd.concat([data.crsp_daily(y, y, cols=["permno", "date", "ret"]) for y in range(1984, 1997)])
    D = d.pivot_table(index="date", columns="permno", values="ret")
    ab = D.sub(D.mean(1), axis=0)
    days = ab.index
    m = m[(m.kd >= "1985-01-01") & (m.kd <= "1996-11-30") & m.permno.isin(ab.columns)].copy()
    P = p.pivot(index="month", columns="permno", values="prc")
    m["month"] = m["anndats"] + pd.offsets.MonthEnd(0)
    m["sue"] = [s_ / P.at[mo, pm] if (mo in P.index and pm in P.columns and P.at[mo, pm] > 0) else np.nan for s_, mo, pm in zip(m.surp, m.month, m.permno)]
    m = m.dropna(subset=["sue"])
    m["q"] = m.groupby("month")["sue"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    ev = {}
    pos = np.searchsorted(days.values, m["kd"].values.astype("datetime64[ns]"))
    A = ab.values
    colix = {c: i for i, c in enumerate(ab.columns)}
    ci = m["permno"].map(colix).values
    for k in range(-3, 11):
        ix = pos + k
        okk = (ix >= 0) & (ix < len(days))
        v = np.full(len(m), np.nan)
        v[okk] = A[ix[okk], ci[okk]]
        ev[k] = {"top": float(np.nanmean(v[m.q.values == 4])), "bot": float(np.nanmean(v[m.q.values == 0])),
                 "abs_all": float(np.nanmean(np.abs(v)))}
    out["event_study_day_vs_kd_bps"] = {k: {kk: round(vv * 1e4, 1) for kk, vv in x.items()} for k, x in ev.items()}
    # timing sensitivity and per-year (same rules otherwise)
    p2 = p.copy(); p2["pct"] = stocks.nyse_pct(p2)
    W = {c: stocks.wide(p2, c) for c in ["ret", "prc", "pct", "me"]}
    el = lambda S: (W["prc"] >= 5) & (W["pct"] >= 0.5) & S.notna() & W["ret"].notna()
    for tag, kw in [("lag5", dict(lag=5, keep=3)), ("skip1", dict(lag=1, keep=3, skip=1)), ("base", dict(lag=1, keep=3))]:
        S = pead.sue_wide(m.drop(columns=["month", "sue", "q"]) if False else pead.surprises(st, ac, pead.link()), W["ret"].index, W["ret"].columns, W["prc"], **kw)
        w = stocks.book(S, el(S), 0.2, np.sqrt(W["me"]))
        r, o = C.performance(w, W["ret"], "1984-10-31", "1996-12-31")
        out[tag] = {k: r[k] for k in ["months", "sr_gross", "sr_net", "alpha_ann", "alpha_t"]}
        if tag == "base":
            out["per_year_net"] = o["net"].groupby(o.index.year).sum().round(4).to_dict()
            out["legs_median"] = [int((w > 0).sum(1).loc["1985":].median()), int((w < 0).sum(1).loc["1985":].median())]
(seal.ROOT / "reports_v2" / "confirm_1_audit.json").write_text(json.dumps(out, indent=1, default=float))
bt.log({"id": "AUDIT1", "family": "confirmation audit", "desc": "rule-6 audit of CONFIRM1 (diagnostics only)", **out})
print(json.dumps(out, indent=1, default=float))
