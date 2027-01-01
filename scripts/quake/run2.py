"""Heat and quakes, version 2: second-month straddles on securities the law was never taught on. Rules: reports_quake/PREREG2.md. Usage: run2.py design | pull | test | held   (test and held run once each, behind a lock)"""
import hashlib, importlib.util, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import run
from netspec.edge import quake as q, quake_eu as eu

spec = importlib.util.spec_from_file_location("kick_run", run.ROOT / "scripts/kick/run.py"); run.kick = importlib.util.module_from_spec(spec); spec.loader.exec_module(run.kick)   # both folders have a run.py
run.COUNT = 1500; OUT, KEEP = run.OUT, run.KEEP
SPAN = {"design": (2006, 2012, "2009-06-30"), "test": (2013, 2024, "2018-12-31")}
CASES = {"LAW": ("law", .5, 5.), "LAW full spread": ("law", 1., 5.), "LAW x2": ("law", 1., 10.), "PLAIN": ("plain", .5, 5.), "KNOWN": ("known", .5, 5.)}
A, B, C = "2012-12-22", "2012-12-21", "2024-12-20"
MAKE = {"far_us_design": lambda: q.panel(1997, 2012, "1998-07-01", B, q.FAR, None, q.BAND2), "far_others_design": lambda: q.panel(2004, 2012, "2005-06-01", B, q.FAR, q.moves_others, q.BAND2), "far_eu_design": lambda: eu.panel(2004, 2012, "2006-01-01", B),
        "far_us_test": lambda: q.panel(2010, 2024, "2012-10-01", C, q.FAR, None, q.BAND2), "far_others_test": lambda: q.panel(2010, 2024, "2012-10-01", C, q.FAR, q.moves_others, q.BAND2), "far_eu_test": lambda: eu.panel(2010, 2023, "2012-10-01", "2023-12-15")}


def load(mode):
    """Group 0: US common stocks, the only teachers. Groups 1 and 2: Europe and the other US securities."""
    L = []
    for m in ("design", "test")[:1 + (mode == "test")]:
        for g, n in enumerate(("us", "eu", "others")):
            f = KEEP / f"far_{n}_{m}.parquet"
            if not f.exists():
                Z = MAKE[f"far_{n}_{m}"](); Z[(Z.fri > B) if m == "test" else (Z.fri <= B)].to_parquet(f, index=False)
            L.append(pd.read_parquet(f).assign(g=g))
    Z = pd.concat(L, ignore_index=True); Z = Z[(Z.y.abs() < 20)].dropna(subset=["h63", "h252", "month", "year", "iv", "y"]).reset_index(drop=True); Z["T"] = Z.t + 10 ** 9 * Z.g; return Z


def log(e):
    e["sha256"] = {f: hashlib.sha256((run.ROOT / f).read_bytes()).hexdigest() for f in ("reports_quake/PREREG2.md", "src/netspec/edge/quake.py", "src/netspec/edge/quake_eu.py", "scripts/quake/run2.py") if (run.ROOT / f).exists()}; e["time"] = time.strftime("%Y-%m-%d %H:%M")
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def main(mode):
    a, b, cut = SPAN[mode]; years = range(a, b + 1)
    if mode != "design":
        os.close(os.open(OUT / f"{mode}2.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    Z = load(mode); now = Z.fri.dt.year.isin(years); print(Z[now].groupby("g").agg(straddles=("y", "size"), days=("t", "nunique"), names=("permno", "nunique"), spread=("hs", "median")).round(3).T.to_string()); teach = (Z.g == 0).to_numpy(); f, tx, W = q.walk_from(Z, years, teach); R = {r: q.walk_from(Z, years, teach, r)[0] for r in q.RIVALS} | {"law": f}; print(pd.DataFrame(W).round(3).to_string()); T, net = {}, {}
    groups = {"fresh": Z.g > 0, "Europe": Z.g == 1, "others": Z.g == 2, "US common": Z.g == 0}
    for nm, k in groups.items():
        k = k & now; F = run.by_cycle(Z[k], years)
        for c, (r, half, bp) in CASES.items():
            o = q.book_by_edge(Z[k], R[r][k], tx[k], half, bp); o["k"] = o.used; T[nm, c], L = run.stats(o, F.reindex(o.index), cut); net[f"{nm} {c}"] = o.net
            if c == "LAW" and nm == "fresh":
                print("loadings", L); o.to_csv(OUT / f"cycles2_{mode}.csv")
        print(nm, "net % by year", {y: round(v * 100, 1) for y, v in net[f"{nm} LAW"].groupby(net[f"{nm} LAW"].index.year).sum().items()}, "doubled costs", {y: round(v * 100, 1) for y, v in net[f"{nm} LAW x2"].groupby(net[f"{nm} LAW x2"].index.year).sum().items()}, flush=True)
    pd.DataFrame(net).to_csv(OUT / f"net2_{mode}.csv"); T = pd.DataFrame(T); print(T["fresh"].astype(float).round(3).to_string()); print(T.loc[["sr", "sr_lo", "t", "ret", "vol", "dsr", "early", "late", "maxdd"], [(g, c) for g in ("Europe", "others", "US common") for c in ("LAW", "LAW full spread", "LAW x2", "KNOWN")]].astype(float).round(2).T.to_string())
    low = lambda c: np.nan_to_num(min(T["fresh", c].sr, T["fresh", c].sr_lo)); L = T["fresh", "LAW"]; bar = {"net Sharpe >= 1": low("LAW") >= 1, "alpha t >= 2": L.t >= 2, "both halves": min(L.early, L.late) > 0, "doubled costs > 0": T["fresh", "LAW x2"].ret > 0, "LAW above PLAIN and KNOWN": low("LAW") > max(low("PLAIN"), low("KNOWN")), "Deflated Sharpe >= 0.95": L.dsr >= .95, "Europe > 0": T["Europe", "LAW"].ret > 0, "others > 0": T["others", "LAW"].ret > 0}
    bar = {k: bool(v) for k, v in bar.items()}; print(bar); log({"mode": mode + "2", "count": run.COUNT, "results": {f"{a} | {b}": v.to_dict() for (a, b), v in T.items()}, "constants": W, "bar": bar})


if __name__ == "__main__":
    if sys.argv[1] == "pull":
        print("US", q.pull(2013, 2024, far=True)); print("Europe", eu.pull(2013, 2023))
    else:
        main(sys.argv[1])
