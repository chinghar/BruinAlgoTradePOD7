"""Atlas on official closes, 1988-2012: which past moves forecast the next day, for the market as a whole and for one country against the rest. Also month-end and weekday drives."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
O = "data/v2/raw/futures_eu/"; K = pd.read_parquet(O + "cash_long.parquet").pivot_table(index="date", columns="name", values="c")
N = ["DAX", "CAC", "FTSE", "AEX", "SMI", "IBEX", "OMX", "BEL"]; K = K[N]; same = K.eq(K.shift(1)); K = K.mask(same); day = K.notna().sum(axis=1) >= 5; K = K[day]; C = np.log(K).ffill(limit=3).diff().clip(-.15, .15); C = C["1988":]
if __name__ == "__main__":
    print(C.shape, C.notna().mean().round(2).to_dict()); sd = C.rolling(60, min_periods=30).std(); Y = (C.shift(-1) / sd).clip(-6, 6); s = lambda a: a.mean() / a.std() * 252 ** .5; cut = [("1988", "1994"), ("1995", "2000"), ("2001", "2006"), ("2007", "2012")]
    def book(x, Y, rv):
        k = x.notna() & Y.notna(); x, Y = x.where(k), Y.where(k)
        if rv: x, Y = x.sub(x.mean(axis=1), axis=0), Y.sub(Y.mean(axis=1), axis=0)
        w = x.div(x.abs().rolling(250, min_periods=60).mean().shift(1)).clip(-3, 3); g = (w * Y).sum(axis=1)[k.sum(axis=1) >= 4] / 8; return f"{s(g):+.2f} [" + " ".join(f"{s(g[a:b]):+.2f}" for a, b in cut) + "]"
    print("gross Sharpe, sign as is (+ means the move goes on): market | country against the rest | the same, one close later")
    for k in (1, 2, 3, 5, 10, 21, 42, 63, 126, 252): z = C.rolling(k, min_periods=max(1, k // 2)).sum() / sd / k ** .5; print(f"r{k:<4d}", book(z, Y, 0), "|", book(z, Y, 1), "|", book(z, Y.shift(-1), 1))
    for l in range(1, 8): z = C.shift(l) / sd; print(f"lag {l}", book(z, Y, 0), "|", book(z, Y, 1))
    m = C.mean(axis=1); i = C.index; per = i.to_period("M"); fwd = pd.Series(1, i).groupby(per).cumsum(); back = pd.Series(1, i)[::-1].groupby(per[::-1]).cumsum()[::-1]
    print("mean return in bp by trading day from month end"); print(pd.DataFrame({f"{a}-{b}": pd.concat([m[a:b][back[a:b] == q].rename(-q).pipe(lambda z: pd.Series({-q: z.mean() * 1e4})) for q in range(8, 0, -1)] + [pd.Series({q: m[a:b][fwd[a:b] == q].mean() * 1e4}) for q in range(1, 9)]) for a, b in cut}).round(0).T.to_string())
