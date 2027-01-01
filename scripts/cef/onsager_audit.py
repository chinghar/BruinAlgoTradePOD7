"""Try to break OWN_M on 2013-2024: later trading, borrow, long only, single funds, months, control books, multiple testing."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import norm
from netspec.edge import cef, onsager as on, seal

A, B = "2013-01-01", "2024-12-31"
P = json.load(open(seal.ROOT / "reports_cef/onsager_params.json"))["M"]["OWN"]
RAW = json.load(open(seal.ROOT / "reports_cef/coefs.json"))["RAW"]
KEY = ("sr_gross", "sr_net", "ann_net", "maxdd", "alpha", "t", "netexp", "cap_musd")


def go(S, **k):
    return on.backtest(S, P["coef"], P["H"], A, B, 12, **{"scale": P["scale"], **k})


def sub(S, keep):
    out = []
    for s in S:
        k = np.array([keep(s, n) for n in s["x"].index])
        out.append({**s, **{c: s[c][k] for c in ("F", "x", "y", "hs", "dv", "sd")}, "P": s["P"][np.ix_(k, k)], "corr": s["corr"][np.ix_(k, k)]})
    return out


def delay(d):
    return d, on.stats(go(on.states(B, "M", "2012-06-30", lag_days=d)), 12)


def main():
    S = on.states(B, "M", "2012-06-30")
    o = go(S); r = {"OWN_M": on.stats(o, 12)}
    con, prev = {}, pd.Series(dtype=float)
    for s in S:  # contribution by fund
        ix = s["F"].index; f = on.forecast(s, P["coef"])
        w = pd.Series(on.step(f.to_numpy(), s["corr"], s["sd"], prev.reindex(ix).fillna(0).to_numpy(), (s["hs"] + 5e-4).to_numpy() / P["H"], .03 / 12), ix)
        prev = w * (1 + s["y"])
        if s["entry"] >= pd.Timestamp(A):
            for k, v in (w * s["y"]).items(): con[k] = con.get(k, 0) + v
    con = pd.Series(con).sort_values(ascending=False); best = set(con.index[:20])
    r["borrow 10%/yr"] = on.stats(go(S, borrow=.10), 12)
    r["cost x2"] = on.stats(go(S, mult=2.0), 12)
    r["long only (no shorting)"] = on.stats(go(S, borrow=1e3, scale=None), 12)
    r["minus 20 best funds (hindsight)"] = on.stats(go(sub(S, lambda s, n: n not in best)), 12)
    r["volume >= $1M/day"] = on.stats(go(sub(S, lambda s, n: s["dv"][n] >= 1e6)), 12)
    r["|discount| < 15%"] = on.stats(go(sub(S, lambda s, n: abs(s["x"][n]) < .15)), 12)
    q = cef.backtest({s["signal"]: {**s, "vol": s["sd"]} for s in S}, RAW, "Q0.2", A, B)
    z = q["net"].reindex(o.index); r["RAW sort (no physics)"] = {**on.stats(o.assign(net=z, gross=q["gross"].reindex(o.index)), 12)}
    print(pd.DataFrame(r).T[list(KEY)].round(3).to_string())
    print("alpha over RAW sort + factors: t = %.2f" % on.stats(o, 12, z)["t"])
    n = o["net"]; print("minus 5 best months: Sharpe %.2f" % on.bt.sharpe(n.sort_values().iloc[:-5], 12), "| worst month %.3f best %.3f" % (n.min(), n.max()))
    print("funds %d, profitable %.2f, top-10 share of gross %.2f" % (len(con), (con > 0).mean(), con.iloc[:10].sum() / con.sum()))
    T, sr = len(n), n.mean() / n.std(); se = np.sqrt((1 - n.skew() * sr + (n.kurt() + 2) / 4 * sr ** 2) / (T - 1))
    for N in (5, 26, 600):
        e = (1 - np.euler_gamma) * norm.ppf(1 - 1 / N) + np.euler_gamma * norm.ppf(1 - 1 / N / np.e)
        print(f"Deflated Sharpe, {N} trials: {norm.cdf((sr - e / np.sqrt(T - 1)) / se):.3f}")


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        m = ex.submit(main); d = [ex.submit(delay, k) for k in (1, 5, 10, 15)]
        m.result(); print(pd.DataFrame({f"trade day {k}": v for k, v in (x.result() for x in d)}).T[list(KEY)].round(3).to_string())
