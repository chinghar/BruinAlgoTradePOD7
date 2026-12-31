"""Realistic costs charged on the trades of the rebuild (reports_engine2/CHECKS.md, check 2). The trades do not change. Usage: costs.py PERIOD [switches of the rebuild]"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebuild as rb

# fee bps, share of a tick, impact at close, impact at open, yearly cost of longs, of shorts, dividend tax
CASES = {"light": (.5, 0, .5, 1.0, .0025, .005, .15), "central": (1.0, .25, 1.0, 2.0, .005, .005, .15), "harsh": (2.0, .5, 1.5, 3.0, .01, .01, .15)}
SIZES = (10, 50, 100, 250, 500)
RATE = {"JPN": .0066 / .0080, "AUS": .66 / .70, "CAN": .73 / .75, "DEU": .98, "NLD": .98, "FIN": .98, "CHE": 1.0, "SWE": .095 / .105, "NOR": .095 / .105, "DNK": .145 / .148}  # today's lower currencies against the rough rates of the engine
AUCTION = {"JPN": (.10, .054), "AUS": (.21, .01), "CAN": (.046, .01), "EUR": (.18, .01)}  # share of the day's volume in the closing and the opening auction, for information
sh = lambda v, n=252: float(v.mean() / v.std() * n ** .5)
month = lambda v: v.groupby(v.index + pd.offsets.MonthEnd(0)).sum()


def facts(market, period, listing):
    """What is known before each day about each stock: volatility, dollar volume, tick over price; and the dividend yield of the day."""
    y0, y1, *_ = rb.PERIOD[period]; f = rb.foreign_feed(market, y0, y1, listing); T, n = f.cl.shape; c = f.cl * f.adj; r = np.full((T, n), np.nan); r[1:] = c[1:] / c[:-1] - 1; sd, adv, tick = (np.full((T, n), np.nan) for _ in range(3)); P = np.round(np.stack([f.op, f.hi, f.lo, f.cl]), 3); m = np.nan_to_num(f.vol) * np.array([RATE[x] for x in f.loc])
    for t in range(22, T):
        x = r[t - 21:t]; k = np.isfinite(x).sum(0); a = np.nansum(x, 0) / np.maximum(k, 1); sd[t] = np.sqrt(np.nansum((x - a) ** 2, 0) / np.maximum(k - 1, 1)); adv[t] = m[t - 21:t].mean(0); g = np.diff(np.sort(P[:, t - 21:t].reshape(-1, n), 0), axis=0); g = np.where(g > 5e-4, g, np.inf).min(0); tick[t] = np.where(np.isfinite(g), g, 0) / f.cl[t - 1]
    dv = np.zeros((T, n)); dv[1:] = np.nan_to_num(np.maximum(f.tr[1:] / f.tr[:-1] - 1, 0)); return f.days, sd, np.maximum(adv, 1e5), np.nan_to_num(tick), dv


def main(period, sw):
    Z = {m: pickle.load(open(rb.OUT / f"{'_'.join([period, m, *sorted(sw)])}.pkl", "rb")) for m in rb.GROUPS}; tot = pd.concat([z["daily"] for z in Z.values()]).groupby(level=0).sum(); k = .10 / (tot.net.std() * 252 ** .5); G, info, PART = {}, {}, {}
    for m, z in Z.items():
        D, sd, adv, tick, dv = facts(m, period, "listing" in sw); ts = np.array([x[0] for x in z["trades"]]); C, O, W = (np.stack([x[i] for x in z["trades"]]).astype(float) * k for i in (1, 2, 3)); day = D[ts]
        A, B = np.abs(C), np.abs(O); sc, so, ac, ao = np.nan_to_num(sd[ts - 1], nan=.02), np.nan_to_num(sd[ts], nan=.02), adv[ts - 1], adv[ts]; tc, to = tick[ts - 1], tick[ts]  # the closing trade belongs to the day before the label
        ic, io = (A ** 1.5 * sc / np.sqrt(ac)).sum(1), (B ** 1.5 * so / np.sqrt(ao)).sum(1); G[m] = pd.DataFrame(dict(gross=z["daily"].gross.to_numpy() * k, to=A.sum(1) + B.sum(1), tick=(A * tc + B * to).sum(1), ic=ic, io=io, long=W.clip(0).sum(1), short=-W.clip(max=0).sum(1), div=(W.clip(0) * dv[ts]).sum(1)), index=day)
        big = lambda w, a, s: np.quantile((w * 5e7 / a / s)[w > 1e-7], [.5, .95]).round(4).tolist(); PART[m] = {"tick over price, bps": round(float((A * tc + B * to).sum() / (A.sum() + B.sum()) * 1e4), 1), "trade / daily volume at $50m, middle and top 5%": big(np.r_[A, B], np.r_[ac, ao], 1), "of the closing auction": big(A, ac, AUCTION[m][0]), "of the opening auction": big(B, ao, AUCTION[m][1])}
    print(period, sw or "as the original"); [print(" ", m, v) for m, v in PART.items()]; U = pd.concat(G.values()).groupby(level=0).sum(); R, best = [], None
    for c, (fee, ts_, yc, yo, ln, st, tax) in CASES.items():
        for s in SIZES:
            net = lambda X: X.gross - fee / 1e4 * X.to - ts_ * X.tick - (yc * X.ic + yo * X.io) * (s * 1e6) ** .5 - ln / 252 * X.long - st / 252 * X.short - tax * X["div"]
            x = net(U); q = month(x); R.append(dict(case=c, capital=s, sr=sh(x), sr_month=sh(q, 12), year=x.mean() * 252, impact=((yc * U.ic + yo * U.io) * (s * 1e6) ** .5).mean() * 252, fee_tick=(fee / 1e4 * U.to + ts_ * U.tick).mean() * 252, hold=(ln / 252 * U.long + st / 252 * U.short + tax * U["div"]).mean() * 252, per_trade_bps=(U.gross - x).sum() / U.to.sum() * 1e4, **{m: sh(net(g)) for m, g in G.items()}))
            if (c, s) == ("central", 50):
                best = x
    R = pd.DataFrame(R); print("gross per trade, bps", round(U.gross.sum() / U.to.sum() * 1e4, 2), "| traded per day / capital", round(U.to.mean(), 2), "| gross a year", round(U.gross.mean() * 252, 3)); print(R.round(3).to_string(index=False)); return best, R, U


if __name__ == "__main__":
    from netspec.edge import bt, data
    sw = sys.argv[2:]; x, R, U = main(sys.argv[1], sw); us = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).rename(columns=str.strip).drop(columns="RF")
    own = pd.concat([z[2] for z in pickle.load(open(f"reports_engine2/{sys.argv[1]}_markets.pkl", "rb"))], axis=1); a, t, _ = bt.alpha(x, us.reindex(x.index).fillna(0.0).join(own.reindex(x.index).fillna(0.0)), 10); cut = "2022-06-30" if sys.argv[1] == "test" else "2025-12-31"
    print("central, $50m: by year Sharpe", x.groupby(x.index.year).apply(sh).round(2).to_dict(), "| halves, % a year", round(x[:cut].mean() * 25200, 1), round(x[pd.Timestamp(cut) + pd.Timedelta(days=1):].mean() * 25200, 1), "| alpha", round(a * 252, 3), "t", round(t, 2)); R.assign(period=sys.argv[1], version=" ".join(sw)).to_csv(rb.ROOT / f"reports_engine2/costs_{'_'.join([sys.argv[1], *sorted(sw)])}.csv", index=False)
