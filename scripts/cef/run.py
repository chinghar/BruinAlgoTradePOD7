"""`cal` = design on 1999-2012; `test BOOK` = the frozen FULL model once on 2013-2024. Rules: reports_cef/PREREG.md."""
import hashlib, json, sys
import numpy as np, pandas as pd
from netspec.edge import cef, seal

OUT = seal.ROOT / "reports_cef"
BOOKS = ["Q0.2", "Q0.35", "Q0.5", "N1", "N0.5", "N0.25"]
MODELS = {"RAW": ["nav"], "OWN": ["nav", "rest"], "FULL": cef.FORCES}


def log(e):
    fs = ["reports_cef/PREREG.md", "src/netspec/edge/cef.py", "scripts/cef/run.py"]
    e["sha256"] = {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in fs}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(S, coefs, books, a, b):
    rows, nets = {}, {}
    for bk in books:
        for m, c in coefs.items():
            o = cef.backtest(S, c, bk, a, b)
            nets[f"{m}_{bk}"] = o
            rows[f"{m}_{bk}"] = cef.stats(o)
        rows[f"FULL_{bk}"]["t_over_OWN"] = cef.stats(nets[f"FULL_{bk}"], base=nets[f"OWN_{bk}"]["net"])["t"]
    return rows, nets


def cal():
    S = cef.panel("2012-12-31")
    coefs = {}
    for m, f in MODELS.items():
        coefs[m], t = cef.fit(S, "1999-01-01", "2012-12-31", f)
        print(m, {k: (round(coefs[m][k], 4), round(t[k], 1)) for k in f})
    rows, _ = table(S, coefs, BOOKS, "2002-01-01", "2012-12-31")
    print(pd.DataFrame(rows).T.round(3).to_string())
    e = pd.Series({t: s["hs"].median() for t, s in S.items()}); n = pd.Series({t: len(s["x"]) for t, s in S.items()})
    print("median half-spread bps / funds by year:", {y: (round(v * 1e4, 1), int(n[n.index.year == y].mean())) for y, v in e.groupby(e.index.year).median().items()})
    json.dump(coefs, open(OUT / "coefs.json", "w"), indent=1)
    log({"mode": "cal", "coefs": coefs, "results": rows})


if __name__ == "__main__":
    cal()
