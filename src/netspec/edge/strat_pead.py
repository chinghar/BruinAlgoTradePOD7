"""Frozen candidate C1: post-earnings-announcement drift on analyst-consensus surprises (SUE), liquid US stocks.

Rules (all decided on 1997-2024 exploration, see reports_v2/confirm_1.md):
- Universe at month-end t: CRSP common stocks (shrcd 10/11) on NYSE/AMEX/NASDAQ, one share class per permco (largest
  market cap), price >= $5, market cap >= NYSE median (NYSE percentile >= 0.5), return available, SUE available.
- SUE: I/B/E/S quarterly actual EPS minus the last next-quarter consensus mean (statsum fpi 6) dated before the
  announcement for that fiscal quarter, divided by the month-end price at t. Usable once 1 business day has passed
  after the known date kd = max(actdats, anndats + 1 bday if announced at/after 16:00 or time missing); the latest
  usable surprise is kept for 3 months. I/B/E/S tickers map to PERMNOs via wrdsapps.ibcrsphist, score <= 2.
- Book: long top quintile, short bottom quintile of SUE, weights proportional to sqrt(market cap) within each leg,
  $1 per leg, rebalanced at each month-end close, held one month.
- Costs: 10 bps one-way on drift-adjusted turnover, plus borrow 0.25%/yr on the $1 short leg.
- Test: net return regressed on FF5 + Mom + ST_Rev (Ken French monthly), Newey-West 6 lags."""
import numpy as np
import pandas as pd

from . import bt, pead, stocks

FACS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]
BPS, BORROW = 10.0, 0.0025


def book(p, statsum, actu):
    p = p.copy()
    p["pct"] = stocks.nyse_pct(p)
    W = {c: stocks.wide(p, c) for c in ["ret", "prc", "pct", "me"]}
    R, P = W["ret"], W["prc"]
    m = pead.surprises(statsum, actu, pead.link())
    S = pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=3)
    el = (P >= 5) & (W["pct"] >= 0.5) & S.notna() & R.notna()
    w = stocks.book(S, el, 0.2, np.sqrt(W["me"]))
    return w, R


def performance(w, R, start, end):
    o = bt.run(w, R, BPS)
    o["net"] = o["net"] - BORROW / 12
    legs = ((w > 0).sum(1)).rename("n_long").to_frame().join((w < 0).sum(1).rename("n_short"))
    o = o[(o.index >= pd.Timestamp(start)) & (o.index <= pd.Timestamp(end))]
    F = stocks.factors_monthly().reindex(o.index)
    a, t, be = bt.alpha(o["net"], F[FACS], 6)
    a2, t2, _ = bt.alpha(o["net"], F[FACS[:-1]], 6)
    return dict(start=str(o.index.min().date()), end=str(o.index.max().date()), months=len(o),
                sr_gross=bt.sharpe(o["gross"], 12), sr_net=bt.sharpe(o["net"], 12), ann_net=o["net"].mean() * 12,
                turnover=o["turnover"].mean(), alpha_ann=a * 12, alpha_t=t, alpha_t_no_strev=t2, betas=be,
                min_leg=int(legs.reindex(o.index).min().min() if len(o) else 0)), o
