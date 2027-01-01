"""E16: concentration audit of the SUE book (NYSE50, lag 1, keep 3): weighting EW / VW / VW capped at 1% / sqrt-ME,
and the VW book with its 20 largest P&L contributors removed (known only ex post: diagnostic, not a strategy)."""
import numpy as np, pandas as pd
from netspec.edge import panel, stocks, bt, ibes, pead

s, a = ibes.load("statsum", 1997, 2024), ibes.load("actu", 1997, 2024)
m = pead.surprises(s, a, pead.link())
p = panel.load("late")
p["pct"] = stocks.nyse_pct(p)
W = {c: stocks.wide(p, c) for c in ["ret", "prc", "pct", "me"]}
R, P, ME = W["ret"], W["prc"], W["me"]
F = stocks.factors_monthly()
S = pead.sue_wide(m, R.index, R.columns, P, lag=1, keep=3)
S.loc[S.index < "1998-01-01"] = np.nan
el = (P >= 5) & (W["pct"] >= 0.5) & S.notna() & R.notna()


def capped(wts, cap):
    w = stocks.book(S, el, 0.2, wts)
    for _ in range(20):
        legp, legn = w.clip(lower=0), (-w).clip(lower=0)
        legp, legn = legp.clip(upper=cap), legn.clip(upper=cap)
        w = legp.div(legp.sum(1), axis=0).fillna(0) - legn.div(legn.sum(1), axis=0).fillna(0)
    return w


books = {"ew": stocks.book(S, el, 0.2), "vw": stocks.book(S, el, 0.2, ME), "vw_cap1pct": capped(ME, 0.01),
         "sqrt_me": stocks.book(S, el, 0.2, np.sqrt(ME))}
res = []
for k, w in books.items():
    r, o = stocks.evaluate(w, R, F, 10)
    contrib = (w * R.shift(-1)).sum()
    res.append(dict(book=k, **{x: v for x, v in r.items() if x != "betas"}, top20=contrib.nlargest(20).sum() / contrib.sum(),
                    maxw=float(w.abs().max(axis=1).median())))
    if k == "vw":
        top = contrib.nlargest(20).index
        print("vw top-20 contributors:", list(top))
        w2 = w.copy(); w2[top] = 0
        for leg in [1, -1]:
            part = w2.where(np.sign(w2) == leg, 0)
            w2 = w2.where(np.sign(w2) != leg, part.div(part.abs().sum(1), axis=0).fillna(0))
        r2, _ = stocks.evaluate(w2, R, F, 10)
        res.append(dict(book="vw_minus_top20(diag)", **{x: v for x, v in r2.items() if x != "betas"}))
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
bt.log({"id": "E16", "family": "I3 PEAD concentration", "desc": "SUE NYSE50 lag1 keep3 quintile: EW, VW, VW capped 1%, sqrt-ME; VW minus its top-20 ex-post contributors (diagnostic); 10bps; alpha FF5+Mom+ST_Rev; 1998-2024",
        "n_configs": len(df), "results": df.round(4).to_dict("records")})
