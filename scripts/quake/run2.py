"""Heat and quakes, version 2: second-month straddles on securities the law was never taught on. Rules: reports_quake/PREREG2.md. Usage: run2.py design | pull | test | repaired | pull2025 | held   (test, repaired and held run once each, behind a lock).
`test` was run on 2027-01-01 with wrong European stock prices; `repaired` is the same test on repaired prices (reports_quake/AMENDMENT2.md)"""
import hashlib, importlib.util, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import run
from netspec.edge import quake as q, quake_eu as eu

spec = importlib.util.spec_from_file_location("kick_run", run.ROOT / "scripts/kick/run.py"); run.kick = importlib.util.module_from_spec(spec); spec.loader.exec_module(run.kick)   # both folders have a run.py
run.COUNT = 1500; OUT, KEEP = run.OUT, run.KEEP
SPAN = {"design": (2006, 2012, "2009-06-30"), "test": (2013, 2024, "2018-12-31")}; SPAN["repaired"] = SPAN["test"]; SPAN["held"] = (2025, 2025, "2025-04-30")
CASES = {"LAW": ("law", .5, 5.), "LAW full spread": ("law", 1., 5.), "LAW x2": ("law", 1., 10.), "PLAIN": ("plain", .5, 5.), "KNOWN": ("known", .5, 5.)}
B, C, LAST = "2012-12-21", "2024-12-20", "2025-08-15"                         # last expiry of the design, test and held-back parts
MAKE = {"far_us_design": lambda: q.panel(1997, 2012, "1998-07-01", B, q.FAR, None, q.BAND2), "far_others_design": lambda: q.panel(2004, 2012, "2005-06-01", B, q.FAR, q.moves_others, q.BAND2), "far_eu_design": lambda: eu.panel(2004, 2012, "2006-01-01", B),
        "far_us_test": lambda: q.panel(2010, 2024, "2012-10-01", C, q.FAR, None, q.BAND2), "far_others_test": lambda: q.panel(2010, 2024, "2012-10-01", C, q.FAR, q.moves_others, q.BAND2), "far_eu_test": lambda: eu.panel(2010, 2023, "2012-10-01", "2023-12-15"),
        "far_us_held": lambda: q.panel(2022, 2025, "2024-10-01", "2025-08-15", q.FAR, None, q.BAND2), "far_others_held": lambda: q.panel(2022, 2025, "2024-10-01", "2025-08-15", q.FAR, q.moves_others, q.BAND2)}
PARTS = {"design": [(g, n, "design") for g, n in enumerate(("us", "eu", "others"))], "held": [(0, "us", "test"), (0, "us", "held"), (2, "others", "held")]}; PARTS["test"] = PARTS["repaired"] = PARTS["design"] + [(g, n, "test") for g, n, _ in PARTS["design"]]


def load(mode):
    """Group 0: US common stocks, the only teachers. Groups 1 and 2: Europe and the other US securities."""
    L = []
    for g, n, m in PARTS[mode]:
        f = KEEP / f"far_{n}_{m}.parquet"
        if not f.exists():
            Z = MAKE[f"far_{n}_{m}"](); Z[{"design": Z.fri <= B, "test": Z.fri > B, "held": Z.fri > C}[m]].to_parquet(f, index=False)
        L.append(pd.read_parquet(f).assign(g=g))
    Z = pd.concat(L, ignore_index=True); Z = Z[(Z.y.abs() < 20) & (Z.fri <= LAST)].dropna(subset=["h63", "h252", "month", "year", "iv", "y"]).reset_index(drop=True); Z["T"] = Z.t + 10 ** 9 * Z.g; return Z


def log(e):
    e["sha256"] = {f: hashlib.sha256((run.ROOT / f).read_bytes()).hexdigest() for f in ("reports_quake/PREREG2.md", "reports_quake/AMENDMENT2.md", "src/netspec/edge/quake.py", "src/netspec/edge/quake_eu.py", "scripts/quake/run2.py") if (run.ROOT / f).exists()}; e["time"] = time.strftime("%Y-%m-%d %H:%M")
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def main(mode):
    a, b, cut = SPAN[mode]; years = range(a, b + 1)
    if mode != "design":
        os.close(os.open(OUT / f"{mode}2.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    Z = load(mode); now = Z.fri.dt.year.isin(years); print(Z[now].groupby("g").agg(straddles=("y", "size"), days=("t", "nunique"), names=("permno", "nunique"), spread=("hs", "median")).round(3).T.to_string()); teach = (Z.g == 0).to_numpy(); f, tx, W = q.walk_from(Z, years, teach); R = {r: q.walk_from(Z, years, teach, r)[0] for r in q.RIVALS} | {"law": f}; print(pd.DataFrame(W).round(3).to_string()); T, net = {}, {}
    groups = {"fresh": Z.g > 0, "Europe": Z.g == 1, "others": Z.g == 2, "US common": Z.g == 0} if mode != "held" else {"all US": Z.g >= 0, "others": Z.g == 2, "US common": Z.g == 0}; whole = list(groups)[0]
    for nm, k in groups.items():
        k = k & now; F = run.by_cycle(Z[k], years)
        for c, (r, half, bp) in CASES.items():
            o = q.book_by_edge(Z[k], R[r][k], tx[k], half, bp); o["k"] = o.used; T[nm, c], L = run.stats(o, F.reindex(o.index), cut); net[f"{nm} {c}"] = o.net
            if mode == "held":      # too few cycles for these
                T[nm, c] |= dict.fromkeys(("sr_lo", "dsr", "alpha", "t"), np.nan)
            if c == "LAW" and nm == whole:
                print("loadings", L if mode != "held" else "not estimated"); o.to_csv(OUT / f"cycles2_{mode}.csv")
        print(nm, "net % by year", {y: round(v * 100, 1) for y, v in net[f"{nm} LAW"].groupby(net[f"{nm} LAW"].index.year).sum().items()}, "doubled costs", {y: round(v * 100, 1) for y, v in net[f"{nm} LAW x2"].groupby(net[f"{nm} LAW x2"].index.year).sum().items()}, flush=True)
    pd.DataFrame(net).to_csv(OUT / f"net2_{mode}.csv"); T = pd.DataFrame(T); print(T[whole].astype(float).round(3).to_string()); print(T.loc[["sr", "sr_lo", "t", "ret", "vol", "dsr", "early", "late", "maxdd"], [(g, c) for g in list(groups)[1:] for c in ("LAW", "LAW full spread", "LAW x2", "KNOWN")]].astype(float).round(2).T.to_string())
    low = lambda c: np.nan_to_num(min(T[whole, c].sr, T[whole, c].sr_lo)); L = T[whole, "LAW"]; bar = {"return > 0": L.ret > 0, "net Sharpe >= 0.5": L.sr >= .5} if mode == "held" else {"net Sharpe >= 1": low("LAW") >= 1, "alpha t >= 2": L.t >= 2, "both halves": min(L.early, L.late) > 0, "doubled costs > 0": T["fresh", "LAW x2"].ret > 0, "LAW above PLAIN and KNOWN": low("LAW") > max(low("PLAIN"), low("KNOWN")), "Deflated Sharpe >= 0.95": L.dsr >= .95, "Europe > 0": T["Europe", "LAW"].ret > 0, "others > 0": T["others", "LAW"].ret > 0}
    bar = {k: bool(v) for k, v in bar.items()}; print(bar); log({"mode": mode + "2", "count": run.COUNT, "results": {f"{a} | {b}": v.to_dict() for (a, b), v in T.items()}, "constants": W, "bar": bar})


if __name__ == "__main__":
    if sys.argv[1] == "pull":
        print("US", q.pull(2013, 2024, far=True)); print("Europe", eu.pull(2013, 2023))
    elif sys.argv[1] == "pull2025":
        from podseven.data import connect
        a = pd.read_sql("select ticker, pends, anndats, anntims, actdats, acttims, value from ibes.actu_epsus where anndats between '2025-01-01' and '2025-12-31' and pdicity = 'QTR' and measure = 'EPS'", connect().connection.connection)
        for c in ("pends", "anndats", "actdats"):
            a[c] = pd.to_datetime(a[c])
        a.to_parquet(q.RAW / "ibes/actu_2025.parquet", index=False); print("reports", len(a), "US", q.pull(2025, 2025, far=True))
    else:
        main(sys.argv[1])
