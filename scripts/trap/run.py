"""`cal`: design 1998-2012. `test`: FULL once on 2013-2024. Rules: reports_trap/PREREG.md."""
import hashlib, json, sys
import numpy as np, pandas as pd
from netspec.edge import bt, cef, seal, trap

OUT = seal.ROOT / "reports_trap"


def log(e):
    e["sha256"] = {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in ("reports_trap/PREREG.md", "src/netspec/edge/trap.py", "scripts/trap/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def books(y0, y1):
    M = trap.load(y0, y1); Z = trap.signals(M)
    return M, Z, {"JUMP": trap.positions(M, Z, Z["fresh"], trap=False), "TRAP": trap.positions(M, Z, Z["own"]), "B": trap.bath(M, Z)}


def table(M, H, a, b):
    nets, rows = {k: trap.backtest(M, h, a, b) for k, h in H.items()}, {}
    for k, o in nets.items():
        z = trap.backtest(M, H[k], a, b, 2.0)
        rows[k] = {**cef.stats(o), "stress_sr": bt.sharpe(z["net"], 12), "stress_ann": z["net"].mean() * 12, "invested": o["inv"].mean(), "beta": np.polyfit(o["univ"], o["net"], 1)[0], "worst": o["net"].min(),
                   "t_over_JUMP": cef.stats(o, nets["JUMP"]["net"])["t"] if k != "JUMP" else np.nan}
    return rows, nets


def purity(M, H, a, b):
    """Entries a year between a and b, and the share delisted by merger within 252 trading days."""
    x = pd.read_parquet(trap.delist_file()); merged = set(x[x.dlstcd.between(200, 399)].permno)
    e = np.argwhere(H & ~np.vstack([np.zeros((1, H.shape[1]), bool), H[:-1]]))
    e = [(i, j) for i, j in e if pd.Timestamp(a) <= M["days"][i] <= pd.Timestamp(b)]
    hit = [M["dead"][j] - i <= 252 and M["dead"][j] < len(M["days"]) and M["ids"][j] in merged for i, j in e]
    return len(e) / ((pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25), np.mean(hit) if hit else 0.0


def cal2():
    a, b = "1998-07-01", "2012-12-31"
    M, Z, H = books(1997, 2012)
    B = H.pop("B"); grid = {}
    for o in (0.1, 0.05, 0.03):
        for h in (0.1, 0.05, 0.03, 0.02):
            K = trap.positions(M, Z, trap.cold(Z, B, o, h)); grid[o, h] = (*purity(M, K, a, "2011-12-31"), K)
    print("own, bath: entries/yr, merger share", {k: (round(v[0]), round(float(v[1]), 2)) for k, v in grid.items()})
    ok = {k: v for k, v in grid.items() if v[0] >= 40}
    good = {k: v for k, v in ok.items() if v[1] >= 0.85}
    pick = max(good, key=lambda k: good[k][0]) if good else max(ok, key=lambda k: ok[k][1])
    H["FULL"] = grid[pick][2]; print("pick by purity", pick)
    rows, nets = table(M, H, a, b)
    print(pd.DataFrame(rows).T.round(3).to_string())
    r, o = rows["FULL"], nets["FULL"]
    print("FULL net by year %", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict())
    go = bool(r["sr_net"] >= 1 and r["t"] >= 2 and r["stress_ann"] > 0 and r["t_over_JUMP"] >= 2)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump({"own": pick[0], "bath": pick[1]}, open(OUT / "frozen.json", "w"))
    log({"mode": "cal2", "pick": pick, "purity": {str(k): v[:2] for k, v in grid.items()}, "results": rows, "continue": go})


if __name__ == "__main__":
    {"cal2": cal2}[sys.argv[1]]()
