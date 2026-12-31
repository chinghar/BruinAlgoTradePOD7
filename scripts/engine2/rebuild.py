"""Independent rebuild of the day-night engine (reports_engine2/CHECKS.md). Imports nothing from src/netspec.
Prices arrive one auction at a time through Feed; Learner and Book only read what has already arrived.
Usage: rebuild.py us | run PERIOD MARKET [orders] [listing] [stops]"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/v2/raw", ROOT / "data/v2/raw/engine/rebuild"
SPANS = (1, 5, 21, 126, 252)
USD = {"JPN": (.0080, 500), "AUS": (.70, 5), "CAN": (.75, 5), "DEU": (1.10, 5), "NLD": (1.10, 5), "FIN": (1.10, 5), "CHE": (1.08, 5), "SWE": (.105, 30), "NOR": (.105, 30), "DNK": (.148, 30)}
GROUPS = {"JPN": ("JPN",), "AUS": ("AUS",), "CAN": ("CAN",), "EUR": ("DEU", "NLD", "CHE", "SWE", "NOR", "DNK", "FIN")}
PERIOD = {"test": (2018, 2024, "2020-01-01", "2024-12-31"), "last": (2018, 2026, "2025-01-01", "2026-12-31")}
SIC_EDGES = np.array([0, 1499, 2099, 2829, 2836, 3569, 3579, 3669, 3999, 4899, 4999, 5999, 6199, 6799, 7369, 7379, 9999])


# ------------------------------------------------------------------ prices
def grid(df, days, ids, col, dtype="float64"):
    out = np.full((len(days), len(ids)), np.nan, dtype); out[days.searchsorted(df.date.to_numpy()), ids.searchsorted(df.id.to_numpy())] = df[col].to_numpy(dtype); return out


class Feed:
    """Holds the price files. open_auction(t) and close_auction(t) hand out one auction; nothing else is given to the engine."""

    def open_auction(self, t):
        return self.op[t] * self.adj[t], np.isfinite(self.op[t])

    def close_auction(self, t):
        return self.cl[t] * self.adj[t], self.cl[t], self.vol[t], self.cap[t]


def foreign_feed(market, y0, y1, listing=False):
    parts, open_days = [], None
    for loc in GROUPS[market]:
        rate, floor = USD[loc]; d = pd.concat([pd.read_parquet(RAW / f"foreign/{loc}_{y}.parquet") for y in range(y0, y1 + 1)], ignore_index=True)
        if listing:  # the extra rows were downloaded later and reach one day further: keep the days of the main files
            x = pd.read_parquet(RAW / f"foreign/dropped_{loc}.parquet"); d = pd.concat([d, x[x.date <= d.date.max()]], ignore_index=True)
        d = d.drop_duplicates(["gvkey", "iid", "date"]); d = d[d.date.dt.year <= y1]; d["money"] = (d.prc * d.vol).fillna(0) * rate; year = d.date.dt.year
        if listing:  # main listing of a year: the one with most volume in the year before (first year of a firm: its first 21 days)
            v = d.groupby(["gvkey", "iid", year.rename("y")]).money.sum().reset_index(); v["y"] += 1; first = d.sort_values("date").groupby(["gvkey", "iid"]).head(21).groupby(["gvkey", "iid"]).agg(money=("money", "sum"), y=("date", lambda x: x.min().year)).reset_index()
            v = pd.concat([v.assign(p=1), first.assign(p=0)]).sort_values(["p", "money"]).drop_duplicates(["gvkey", "y"], keep="last"); d = d.assign(y=year).merge(v[["gvkey", "iid", "y"]], on=["gvkey", "iid", "y"])
        else:
            best = d.groupby(["gvkey", "iid"]).money.sum().sort_values().reset_index().groupby("gvkey").tail(1); d = d.merge(best[["gvkey", "iid"]], on=["gvkey", "iid"])
        live = (d.vol > 0) & (d.prcstd != 5); share = live.groupby(d.date).mean(); good = set(share[share > .6].index); open_days = good if open_days is None else open_days & good
        d["op"] = d.open.where(live & (d.open > 0)); d["adj"] = d.tr.fillna(1) / d.aj.fillna(1); d["cap"] = np.where(d.sho > 0, d.prc * d.sho * rate, np.nan); d["fine"] = (d.prc >= floor).astype(float); d["loc"] = loc; parts.append(d)
    d = pd.concat(parts).rename(columns={"gvkey": "id"}); d = d[d.date.isin(open_days)]; f = Feed(); f.days = pd.DatetimeIndex(sorted(open_days)); f.ids = pd.Index(sorted(d.id.unique()))
    f.op, f.cl, f.adj, f.vol, f.cap, f.hi, f.lo = (grid(d, f.days, f.ids, c) for c in ("op", "prc", "adj", "money", "cap", "hi", "lo")); f.fine, f.tr = grid(d, f.days, f.ids, "fine") == 1, grid(d, f.days, f.ids, "tr")
    sic = pd.read_parquet(RAW / "foreign/sic.parquet").set_index("gvkey").sic; f.sic = pd.to_numeric(sic, errors="coerce").reindex(f.ids).to_numpy(float); home = d.drop_duplicates("id").set_index("id")["loc"].reindex(f.ids).to_numpy(); names = sorted(set(home)); f.loc = home; f.home = np.stack([home == n for n in names], 1).astype(float) if len(names) > 1 else np.zeros((len(home), 0))
    f.money = 1e7; return f


def us_feed(y0=2004, y1=2024):
    o = pd.concat([pd.read_parquet(RAW / f"engine/open_{y}.parquet", columns=["permno", "date", "open", "prc", "dv"]) for y in range(y0, y1 + 1)]).drop_duplicates(["date", "permno"]); keep = np.sort(o.permno[o.dv > 2.5e7].unique()); o = o[o.permno.isin(keep)].rename(columns={"permno": "id"})
    r = pd.concat([pd.read_parquet(RAW / f"crsp_{y}.parquet", columns=["permno", "date", "ret"], filters=[("permno", "in", list(keep))]) for y in range(y0, y1 + 1)]).drop_duplicates(["date", "permno"]).rename(columns={"permno": "id"})
    f = Feed(); f.days, f.ids = pd.DatetimeIndex(sorted(r.date.unique())), pd.Index(keep); ret = grid(r, f.days, f.ids, "ret"); f.cl = grid(o, f.days, f.ids, "prc"); f.op = np.where(np.isfinite(ret), grid(o, f.days, f.ids, "open"), np.nan); f.vol = np.nan_to_num(grid(o, f.days, f.ids, "dv")); f.fine = f.cl >= 10; f.money = 2.5e7
    f.ret = ret; return f


# ------------------------------------------------------------------ learning
def spread(a, least):
    """Sample deviation of each column, missing where fewer than `least` values."""
    n = np.isfinite(a).sum(0); m = np.nansum(a, 0) / np.maximum(n, 1); return np.where(n >= least, np.sqrt(np.nansum((a - m) ** 2, 0) / np.maximum(n - 1, 1)), np.nan)


class Learner:
    """Remembers what has arrived. State names: N, Y are the night and day returns; eN, eY the same against the universe average."""

    def __init__(s, T, n, money, start=0, taught=None):
        s.N, s.Y, s.eN, s.eY = (np.full((T, n), np.nan, "float32") for _ in range(4)); s.R, s.vol = np.full((T, n), np.nan, "float32"), np.zeros((T, n), "float32"); s.fine = np.zeros((T, n), bool); s.ok = np.zeros((T, n), bool); s.money, s.start, s.taught = money, start, taught
        s.sums = {k: [np.zeros((10, 10)), np.zeros(10), 0.0] for k in "NY"}; s.now = {k: [np.zeros((10, 10)), np.zeros(10), 0.0] for k in "NY"}; s.q, s.wait, s.beta, s.known = None, {}, {}, {}

    def morning(s, t, quarter):
        """Before the open of day t: who is in the universe, and at a new quarter the rule is refitted."""
        a = max(t - 126, 0); s.ok[t] = (t >= 126) & s.fine[t - 1] & (s.vol[max(t - 21, 0):t].mean(0) >= s.money) & (np.isfinite(s.R[a:t]).sum(0) >= 120) if t >= 15 else False
        if quarter != s.q:
            for k in "NY":
                if s.q is not None:
                    s.sums[k] = [x * .5 ** (1 / 40) + y for x, y in zip(s.sums[k], s.now[k])]; s.now[k] = [np.zeros((10, 10)), np.zeros(10), 0.0]
                A, b, n = s.sums[k]; s.known[k, quarter] = A, b, n
                if s.taught:
                    a0, b0, n0 = s.taught[k, min(quarter, max(j for _, j in s.taught))]; A, b = A + a0 * 1e5 / n0, b + b0 * 1e5 / n0
                s.beta[k] = np.linalg.solve(A + .01 * np.trace(A) / 10 * np.eye(10), b) if np.trace(A) > 0 else None
            s.q = quarter

    def arrive(s, t, k, x):
        """A night (k = N) or day (k = Y) return arrives: store it and learn from the forecast that was waiting for it."""
        raw, rel = (s.N, s.eN) if k == "N" else (s.Y, s.eY); raw[t] = x; m = np.nanmean(x[s.ok[t]]) if np.isfinite(x[s.ok[t]]).any() else np.nan; rel[t] = np.clip(x - m, -.25, .25)
        return x - m

    def learn(s, k, out):
        if k in s.wait:
            X, i, sd = s.wait.pop(k); y = np.clip(out[i] / sd, -5, 5); g = np.isfinite(y); X, y = X[g], y[g]; a = s.now[k]; a[0] += X.T @ X; a[1] += X.T @ y; a[2] += g.sum()

    def traits(s, i, tN, tY):
        """Ten states of stocks i from nights up to tN and days up to tY."""
        cols = []
        for rel, t in ((s.eN, tN), (s.eY, tY)):
            h = rel[max(t - 251, s.start):t + 1][:, i].astype(float); sd = np.maximum(spread(h[-60:], 40), .002)
            for w in SPANS:
                p = h[-w:]; n = np.isfinite(p).sum(0); z = np.nansum(p, 0) / np.maximum(n, 1) * w ** .5 / sd; cols.append(np.where((n >= (1 if w == 1 else max(w * 4 // 5, 4))), z, np.nan))
        return np.nan_to_num(np.clip(np.stack(cols, 1), -4, 4))

    def forecast(s, k, t, tN, tY, sd):
        """Forecast of the next night or day for the universe of day t; the states wait for the outcome."""
        i = np.flatnonzero(s.ok[t]); X = s.traits(i, tN, tY); s.wait[k] = X, i, sd[i]; f = np.full(len(sd), np.nan)
        if s.beta.get(k) is not None:
            f[i] = X @ s.beta[k] * sd[i]
        return f

    def size(s, k, t):
        rel = s.eN if k == "N" else s.eY; return np.maximum(spread(rel[max(t - 59, s.start):t + 1].astype(float), 40), .002)


def teach_us():
    f = us_feed(); T, n = f.ret.shape; L = Learner(T, n, f.money); D = f.days; q = D.year * 4 + D.quarter - 1
    for t in range(T):
        L.morning(t, int(q[t])); day = f.cl[t] / f.op[t] - 1; day = np.where(np.isfinite(f.ret[t]), np.where(np.isfinite(day), day, 0.0), np.nan); night = (1 + f.ret[t]) / (1 + day) - 1
        if t:
            L.learn("N", L.arrive(t, "N", night)); L.learn("Y", L.arrive(t, "Y", day))
        else:
            L.arrive(t, "N", night); L.arrive(t, "Y", day)
        L.R[t], L.vol[t], L.fine[t] = f.ret[t], f.vol[t], f.fine[t]
        if L.ok[t].any():
            sN, sY = L.size("N", t), L.size("Y", t - 1); L.forecast("N", t, t, t - 1, sN); L.forecast("Y", t, t, t, sY)
    OUT.mkdir(exist_ok=True); pickle.dump(L.known, open(OUT / "us_sums.pkl", "wb")); return L.known


# ------------------------------------------------------------------ trading
def admm(g, A, p, c, h, m, tol=1e-9, most=4000):
    """min z'(I + AA')z / 2 - g'z + sum c|z - p| + h max(-z, 0) with |z| <= m, by splitting."""
    rho = 1.0; k = A.shape[1]; M = np.linalg.inv((1 + rho) * np.eye(k) + A.T @ A); u = np.clip(p, -m, m); y = np.zeros_like(u); lo, hi = np.minimum(p, 0), np.maximum(p, 0)
    for it in range(most):
        r = g + rho * u - y; x = (r - A @ (M @ (A.T @ r))) / (1 + rho); v = x + y / rho
        # the penalty has slope -c-h below both kinks, +c above both; between them -c if p > 0, c-h if p < 0
        mid = np.where(p > 0, -c, c - h); a, b, z = v - (-c - h) / rho, v - c / rho, v - mid / rho; new = np.clip(np.where(a < lo, a, np.where(b > hi, b, np.clip(z, lo, hi))), -m, m)
        y = y + rho * (x - new); gap = max(np.abs(x - new).max(), np.abs(new - u).max()); u = new
        if gap < tol:
            break
    return u


class Book:
    def __init__(s, f, L, T):
        s.f, s.L = f, L; code = np.searchsorted(SIC_EDGES, np.nan_to_num(f.sic, nan=9999.0), side="left"); s.fixed = np.concatenate([np.stack([code == c for c in range(1, 17) if (code == c).any()], 1).astype(float), f.home], 1); s.FN, s.FY = [], []; s.logcap = np.full(f.cl.shape[1], np.nan)

    def exposures(s, t):
        L = s.L; ok = L.ok[t]; n = len(ok)

        def rank(x):
            out = np.zeros(n); i = np.flatnonzero(ok & np.isfinite(x)); out[i] = (rankdata(x[i]) / max(len(i), 1) - .5) * 2; return out
        mom = np.log1p(np.nan_to_num(L.R[max(t - 252, 0):t].astype(float))).sum(0) if t >= 126 else np.full(n, np.nan); both = (L.N[max(t - 60, L.start):t] + L.Y[max(t - 60, L.start):t]).astype(float); v = spread(both, 40) if len(both) else np.full(n, np.nan)
        return np.column_stack([np.ones(n), rank(s.logcap), rank(mom), rank(v), s.fixed])

    def factor(s, t, x, E):
        i = np.flatnonzero(s.L.ok[t] & np.isfinite(x))
        if len(i) <= 40:
            return np.full(E.shape[1], np.nan)
        Z = E[i]; K = Z.T @ Z; return np.linalg.solve(K + 1e-3 * np.trace(K) / len(K) * np.eye(len(K)), Z.T @ np.clip(x[i], -.25, .25))

    def target(s, f, w, E, past, sd, free, told, fee, risk=230.0, cap=.02):
        """New holdings. past: factor returns known by now."""
        H = np.array(past[-250:]); H = H[np.isfinite(H).all(1)]; C = np.cov(H, rowvar=False); C = .7 * C + .3 * np.diag(np.diag(C)); i = np.flatnonzero((np.isfinite(f) | (w != 0)) & free & np.isfinite(sd)); new = np.where(free & ~np.isfinite(sd), 0.0, w)
        if len(i):
            q = sd[i]; ev, V = np.linalg.eigh(C); A = E[i] @ (V * np.sqrt(np.maximum(ev, 0))) / q[:, None]; new[i] = admm(np.nan_to_num(f[i]) / risk / q, A, w[i] * q, told / 1e4 / risk / q, fee / risk / q, cap * q) / q
        return new


def simulate(period, market, orders=False, listing=False, stops=False):
    y0, y1, first, end = PERIOD[period]; f = foreign_feed(market, y0, y1, listing); D = f.days; T, n = f.cl.shape; q = np.asarray(D.year * 4 + D.quarter - 1)
    # first day from which 90% of the liquid stocks have an opening price
    P = Learner(T, n, f.money); share = np.zeros(T)
    prev = np.full(n, np.nan)
    for t in range(T):
        P.ok[t] = (t >= 126) & P.fine[t - 1] & (P.vol[max(t - 21, 0):t].mean(0) >= P.money) & (np.isfinite(P.R[max(t - 126, 0):t]).sum(0) >= 120) if t >= 15 else False; c, raw, v, _ = f.close_auction(t); P.R[t] = c / prev - 1; prev = c; P.vol[t] = np.nan_to_num(v); P.fine[t] = f.fine[t]; share[t] = np.isfinite(f.op[t][P.ok[t]]).mean() if P.ok[t].any() else 0
    start = next(t for t in range(T) if share[t] >= .9 and np.median(share[t:t + 21]) >= .9)
    taught = pickle.load(open(OUT / "us_sums.pkl", "rb")); L = Learner(T, n, f.money, start, taught); B = Book(f, L, T); L.R, L.vol, L.fine = P.R * np.nan, np.zeros_like(P.vol), np.zeros_like(P.fine); del P
    s0 = D.searchsorted(pd.Timestamp(first)) - 5; w = np.zeros(n); prev = np.full(n, np.nan); fY = None; rows, trades, gone = [], [], []; gN = np.zeros(n); E = Eo = None; sYo = None
    for t in range(T):
        L.morning(t, int(q[t])); on = t >= start; trade = s0 < t and D[t] <= pd.Timestamp(end); o, has = f.open_auction(t); night = o / prev - 1; has = has & np.isfinite(night); night = np.where(has, night, np.nan)
        if on:
            En = B.exposures(t); B.FN.append(B.factor(t, night, En)); L.arrive(t, "N", night)
            waiting = L.wait.pop("N", None)  # last evening's states; they meet their outcome once a missing open is settled at the close
        if trade:  # ---- opening auction of day t: from the night book to the day book, forecasts made last evening
            held = w * (1 + np.nan_to_num(night)); mark = w if orders else held; d = B.target(fY, mark, E, B.FY[:-1], sYo, has, 8.0, 0.0); step_ = d - mark; step_ = np.where(has, step_ * (1 + np.nan_to_num(night)) if orders else step_, 0.0); d = held + step_; to_open = step_; night_gain = w * np.nan_to_num(night); w_night = w; w = d
        # ---- night orders are decided before the close of day t arrives
        if on:
            sN = L.size("N", t); fN = L.forecast("N", t, t, t - 1, sN) if L.ok[t].any() else np.full(n, np.nan); deciding = t >= s0 and t + 1 < T and D[t + 1] <= pd.Timestamp(end)
            if deciding and orders:
                nt = B.target(fN, w, En, B.FN, sN, has, 8.0, .01 / 252); plan = nt - w
        c, raw, v, cap = f.close_auction(t); full = c / prev - 1; day = np.where(has, c / o - 1, np.where(np.isfinite(full), 0.0, np.nan)); late = np.where(~has & np.isfinite(full), full, np.nan)  # no open: the whole move arrives at the close
        if on:
            if np.isfinite(late).any():
                night = np.where(np.isfinite(late), late, night)
            x, tonight = L.arrive(t, "N", night), L.wait.pop("N", None)
            if waiting is not None:
                L.wait["N"] = waiting; L.learn("N", x)
            if tonight is not None:
                L.wait["N"] = tonight
            x = L.arrive(t, "Y", day); L.learn("Y", x) if t > start else None; B.FY.append(B.factor(t, day, En))
        if trade:
            late0 = np.nan_to_num(late); dead = ~np.isfinite(full) & (w != 0); loss = -.3 * np.abs(w) * dead if stops else np.zeros(n); g1 = (night_gain + w * late0 * 1.0).sum(); g2 = (w * np.nan_to_num(np.where(has, day, 0.0))).sum() + loss.sum()
            if dead.any():
                gone += [(str(D[t].date()), f.ids[j], w[j]) for j in np.flatnonzero(dead)]
            rows.append([D[t], g1, g2, np.abs(to_close).sum() + np.abs(to_open).sum(), -np.minimum(w_night, 0).sum(), np.abs(w_night).sum(), np.abs(w).sum()]); trades.append((t, to_close.astype("float32"), to_open.astype("float32"), w_night.astype("float32"))); w = np.where(dead, 0.0, w * (1 + late0) * (1 + np.nan_to_num(np.where(has, day, 0.0))))
        L.R[t], L.vol[t], L.fine[t] = full, np.nan_to_num(v), f.fine[t]; free = np.isfinite(full) if not on else has & np.isfinite(full)
        if on and deciding:  # ---- closing auction of day t: into the night book
            if orders:
                ch = np.where(free, plan * (1 + np.nan_to_num(day)), 0.0); w = w + ch
            else:
                nt = B.target(fN, w, En, B.FN, sN, free, 8.0, .01 / 252); ch = nt - w; w = nt
            to_close = ch
        if on:
            sYo = L.size("Y", t - 1); fY = L.forecast("Y", t, t, t, sYo) if L.ok[t].any() else np.full(n, np.nan); E = En
        with np.errstate(divide="ignore", invalid="ignore"):
            B.logcap = np.log(cap)
        prev = c
    o = pd.DataFrame(rows, columns="date night day to short lev levday".split()).set_index("date"); o["gross"] = o.night + o.day; o["net"] = o.gross - 1.5e-4 * o.to - .005 / 252 * o.short; o = o.loc[first:end]
    return dict(daily=o, trades=[x for x in trades if D[x[0]] >= pd.Timestamp(first)], gone=gone, start=str(D[start].date()), beta=L.beta)


if __name__ == "__main__":
    if sys.argv[1] == "us":
        teach_us()
    else:
        p, m, *sw = sys.argv[2:]; r = simulate(p, m, *(x in sw for x in ("orders", "listing", "stops"))); pickle.dump(r, open(OUT / f"{'_'.join([p, m, *sorted(sw)])}.pkl", "wb")); x = r["daily"].net; print(m, p, sw, "from", r["start"], "days", len(x), "net Sharpe", round(x.mean() / x.std() * 252 ** .5, 3), "gone", len(r["gone"]))
