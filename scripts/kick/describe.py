"""Descriptive tables for the paper: what is left of a kick, the kick's pull by size, coefficients, securities a day, and facts about the book. Written after all runs; changes no rule. Totals only, no single stock.
Usage: describe.py ring | model | book | split   (writes reports_kick/checks/)"""
import gc, sys, warnings
warnings.filterwarnings("ignore")
sys.path[:0] = ["src", "scripts/kick"]
import numpy as np, pandas as pd
import run as r, run2 as v
from netspec.edge import bt, kick as k

OUT = r.OUT / "checks"; SPANS = (("2006-2012", 2006, 2012), ("2013-2024", 2013, 2024), ("2025-2026", 2025, 2026))


def ring():
    """Share of a kick that is left later on: daily cross-sectional regressions of the later price, relative to the auction price, on the kick (weights 1/variance, common stocks, kick measured at 16:00)."""
    rows, size, years = [], [], []
    for name, y0, y1 in SPANS:
        F, D, ids = k.load(y0 - 1, y1); P = k.panel(F, D, ids); mid = lambda b, a: ((b + a) / 2).where((b > 0) & (a >= b)); adj = (1 + P["R"]) * P["P"].shift() / P["P"]  # splits and dividends
        x, ok = P["k"].clip(-.03, .03).to_numpy(), P["ok"].to_numpy(); w = (1 / P["sd"] ** 2).to_numpy(); use = np.flatnonzero(D.year >= y0); cum = {n: (1 + P["R"].shift(-1)).rolling(n).apply(np.prod, raw=True).shift(1 - n) - 1 if n > 1 else P["R"].shift(-1) for n in (1, 2, 3, 5)}
        Y = {"next open": mid(F["ob"], F["oa"]).shift(-1) * adj.shift(-1) / P["P"] - 1, "next 13:00": mid(F["mb"], F["ma"]).shift(-1) * adj.shift(-1) / P["P"] - 1, "next 16:00": mid(F["cb"], F["ca"]).shift(-1) * adj.shift(-1) / P["P"] - 1, **{f"close +{n}": c for n, c in cum.items()}}
        for n, y in Y.items():
            y = y.clip(-.25, .25).to_numpy(); b = []
            for t in use:
                g = ok[t] & np.isfinite(y[t])
                if g.sum() > 100:
                    W, X, Z = w[t, g], x[t, g], y[t, g]; X = X - W @ X / W.sum(); Z = Z - W @ Z / W.sum(); b.append((D[t].year, (W * X) @ Z / ((W * X) @ X)))
            z = pd.DataFrame(b, columns=["year", "b"]); b = z.b.to_numpy()
            if n == "close +1":
                years += [(y_, 1 + q.mean(), q.std() / len(q) ** .5, len(q)) for y_, q in z.groupby("year").b]
            b = np.array(b); rows.append((name, n, 1 + b.mean(), b.std() / len(b) ** .5, len(b)))
        u = (P["k"] / P["sd"]).where(P["ok"]).to_numpy()[use]; y = P["R"].shift(-1); y = (y.sub(y.where(P["ok"]).mean(axis=1), axis=0) / P["sd"]).clip(-5, 5).to_numpy()[use]; edges = (0, .02, .05, .1, .15, .2, .3, .4, .6, 1.0)
        for lo, hi in zip(edges, edges[1:]):
            m = (np.abs(u) >= lo) & (np.abs(u) < hi) & np.isfinite(y); d = np.where(m, -np.sign(u) * y, np.nan); day = np.nanmean(d, axis=1); day = day[np.isfinite(day)]; size.append((name, lo, hi, np.abs(u[m]).mean(), day.mean(), day.std() / len(day) ** .5, int(m.sum())))
        print(name, "done", flush=True); del F, P, Y, cum; gc.collect()
    pd.DataFrame(rows, columns="period time left se days".split()).to_csv(OUT / "ring.csv", index=False); pd.DataFrame(years, columns="year left se days".split()).to_csv(OUT / "years.csv", index=False); pd.DataFrame(size, columns="period lo hi kick back se n".split()).to_csv(OUT / "size.csv", index=False)


def model():
    """Coefficients as fitted each January, and securities a day."""
    N = {}
    for kind in ("stocks", "others"):
        F, D, ids = k.load(2004, 2026, kind); P = k.panel(F, D, ids); N[kind] = P["ok"].sum(axis=1)[~k.half_days(D)].groupby(D[~k.half_days(D)].year).mean().loc[2013:]
        if kind == "stocks":
            S = k.states(P, {**k.peers(P), **k.week(P)}); pd.DataFrame(k.fit(P, S, v.USE, range(2013, 2027)), index=v.USE).T.to_csv(OUT / "coefficients.csv", index_label="year"); del S
        del F, P; gc.collect()
    pd.DataFrame(N).to_csv(OUT / "universe.csv", index_label="year")


def book():
    """Positions, exchanges, fees in cents a share, and dearer shorts, from the saved lists of positions."""
    out = []
    for a, b, f in ((2013, 2024, "test"), (2025, 2026, "last")):
        t = pd.read_parquet(k.RAW / f"trades_{a}_{b}.parquet", columns=["day", "permno", "h", "q"]); t["day"] = pd.to_datetime(t.day); q = pd.concat([pd.read_parquet(k.RAW / f"iid_{s}{y}.parquet", columns=["date", "permno", "cprc", "exchcd"]) for s in ("", "others_") for y in range(a, b + 1)]).drop_duplicates(["permno", "date"]); q["date"] = pd.to_datetime(q.date)
        g = t.q.abs().groupby(t.day).sum() / 5e7; short = t.q.clip(upper=0).abs().groupby(t.day).sum() / 5e7; d = {"period": f"{a}-{b}", "gross": g.mean(), "gross_peak": g.max(), "peak_day": str(g.idxmax().date()), "short_share": short.sum() / g.sum()}
        t = t[(t.q - t.h).abs() > 1].merge(q, left_on=["permno", "day"], right_on=["permno", "date"], how="left"); w = (t.q - t.h).abs(); z = t.cprc > 0; d["fee_per_share"] = (1e-4 * w[z] + .0025 * w[z] / t.cprc[z]).sum() / (w[z] / t.cprc[z]).sum(); d |= {f"venue_{n}": w[t.exchcd == c].sum() / w[t.exchcd.notna()].sum() for c, n in ((1, "NYSE"), (2, "American"), (3, "Nasdaq"), (4, "Arca"), (5, "BZX"))}
        e = pd.read_csv(r.OUT / f"daily2_{f}.csv", index_col=0, parse_dates=True)["both FULL"]; i = e.index; s = short.copy(); s.index = [i[min(i.searchsorted(x, "right"), len(i) - 1)] for x in s.index]
        for fee in (2, 5):
            x = e - s.groupby(level=0).sum().reindex(i).fillna(0) * (fee / 100 - .005) / 252; d[f"short{fee}_sr"], d[f"short{fee}_month"] = bt.sharpe(x, 252), bt.sharpe(x.groupby(x.index.to_period("M")).sum(), 12)
        out.append(d); del t, q; gc.collect()
    pd.DataFrame(out).set_index("period").T.to_csv(OUT / "book.csv"); print(pd.DataFrame(out).T.to_string())


def split():
    """Profit before the hedge from the day's trades and from positions already held, in return against the average common stock of the day; and what the day's trades earn by size of kick. Year by year, to stay small in memory."""
    out, bins, edges = [], [], (0, 6, 15, 25, np.inf)
    for a, b in ((2013, 2024), (2025, 2026)):
        T, B = np.zeros(4), np.zeros((4, 2))
        for y in range(a, b + 1):
            t = pd.read_parquet(k.RAW / f"trades_{a}_{b}.parquet", columns=["day", "permno", "h", "q", "k", "y", "cost"], filters=[("day", ">=", pd.Timestamp(y, 1, 1)), ("day", "<", pd.Timestamp(y + 1, 1, 1))]); ids = pd.read_parquet(k.RAW / f"iid_{y}.parquet", columns=["permno"]).permno.unique()
            x = (t.y - t.y.where(t.permno.isin(ids)).groupby(t.day).transform("mean")).to_numpy(); d = (t.q - t.h).to_numpy(); w = np.abs(d); c = t.k.abs().to_numpy() * 1e4; T += [np.nansum(d * x) / 1e6, np.nansum(t.h * x) / 1e6, t.cost.sum() / 1e6, w.sum() / 1e6]
            for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
                m = (c > lo) & (c <= hi); B[i] += w[m].sum() / 1e6, np.nansum((d * x)[m]) / 1e6
            del t; gc.collect()
        out.append((f"{a}-{b}", *T)); bins += [(f"{a}-{b}", n, w_, g / w_ * 1e4) for n, (w_, g) in zip(("0-6", "6-15", "15-25", "25+"), B)]
    pd.DataFrame(out, columns="period new held cost traded".split()).to_csv(OUT / "split.csv", index=False); pd.DataFrame(bins, columns="period kick_bp traded back_bp".split()).to_csv(OUT / "split_size.csv", index=False)


if __name__ == "__main__":
    {"ring": ring, "model": model, "book": book, "split": split}[sys.argv[1]]()
