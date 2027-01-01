"""Two-clock book (reports_clocks/PREREG.md). Usage: run.py design | test | held. `test` and `held` can be started once: a lock file is written first."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from netspec.edge import bt, clocks as c, data, ratchet  # noqa: E402

OUT = ROOT / "reports_clocks"; SPAN = {"design": (2005, 2012, "2008-12-31"), "test": (2013, 2024, "2018-12-31"), "held": (2025, 2026, "2025-12-31")}; COUNT = 1000  # strategies, measures and book variants tried before the freeze, rounded up


def factors():
    return data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).drop(columns="RF").rename(columns=str.strip).dropna()


def dsr(x, n):
    """Chance that the true monthly Sharpe beats the best of n worthless strategies."""
    z, T = x.mean() / x.std(), len(x); top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(T - 1); return norm.cdf((z - top) * np.sqrt(T - 1) / np.sqrt(1 - x.skew() * z + (x.kurt() + 2) / 4 * z ** 2))


def stats(o, F, cut):
    x = o.net; al, t, B = bt.alpha(x, F, 10); m = x.groupby(x.index + pd.offsets.MonthEnd(0)).sum(); e = x.cumsum(); p = x[:cut], x[cut:]
    return dict(days=len(x), sr=bt.sharpe(x, 252), sr_month=bt.sharpe(m, 12), sr_lo=ratchet.lo_sharpe(m), gross_sr=bt.sharpe(o.gross, 252), alpha=al * 252, t=t, dsr=dsr(m, COUNT), ret=x.mean() * 252, vol=x.std() * 252 ** .5, cost=o.cost.mean() * 252, turn=o.turn.mean(), names=o.names.mean(), maxdd=(e - e.cummax().clip(lower=0)).min(),
                worst=x.min(), early=p[0].mean() * 252, late=p[1].mean() * 252, edge_bp=o.gross.sum() / o.turn.sum() * 1e4, paid_bp=o.cost.sum() / o.turn.sum() * 1e4, years={int(y): round(bt.sharpe(z, 252), 2) for y, z in x.groupby(x.index.year)})


def main(mode):
    y0, y1, cut = SPAN[mode]; t0 = time.time(); say = lambda *a: print(*a, "| sec", round(time.time() - t0), flush=True)
    if mode != "design":
        os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    Q = c.panel(y0, y1); say("panel", Q["ok"].shape, "days with tape", len(Q["taped"])); F = factors(); win = slice(f"{y0}-01-01", f"{y1}-12-31"); R, days = {}, {}
    for name, w in c.MODELS.items():
        L = c.fade(c.signal(Q, w)); H = c.target(Q, L) * c.cool(Q)
        runs = {name: {}} | ({f"{name} doubled costs": dict(mult=2.), f"{name} a day late": dict(lag=1), f"{name} $3M": dict(capital=3e6), f"{name} $30M": dict(capital=3e7), f"{name} $100M": dict(capital=1e8)} if name == "FULL" else {})
        for k, kw in runs.items():
            o = c.trade(Q, H, **kw)[win]; R[k] = stats(o, F, cut); days[k] = o.net; s = R[k]; say(f"{k:24s} net {s['sr']:.2f} / {s['sr_month']:.2f} / Lo {s['sr_lo']:.2f} gross {s['gross_sr']:.2f} alpha {s['alpha']:.3f} t {s['t']:.2f} DSR {s['dsr']:.3f} ret {s['ret']:.3f} vol {s['vol']:.3f} dd {s['maxdd']:.3f} turn {s['turn']:.2f} halves {s['early']:.3f} {s['late']:.3f} years {s['years']}")
    f, d, p = R["FULL"], R["FULL doubled costs"], R["PLAIN"]; low = min(f["sr"], f["sr_month"], f["sr_lo"])
    bar = {"net Sharpe >= 1 (lowest of three)": low >= 1, "alpha t >= 2": f["t"] >= 2, "both halves positive": min(f["early"], f["late"]) > 0, "positive at doubled costs": d["ret"] > 0, "above the plain version": f["sr"] > p["sr"] and f["sr_month"] > p["sr_month"], "Deflated Sharpe >= 0.95": f["dsr"] >= .95} if mode != "held" else {"return above 0": f["ret"] > 0, "net Sharpe >= 0.5": min(f["sr"], f["sr_month"]) >= .5}
    print(json.dumps(bar, indent=1, default=bool)); print(mode, "PASS" if all(bar.values()) else "FAIL"); pd.DataFrame(days).to_csv(OUT / f"daily_{mode}.csv", float_format="%.8f")
    sha = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in ("reports_clocks/PREREG.md", "src/netspec/edge/clocks.py", "scripts/clocks/run.py") if (ROOT / n).exists()}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps({"mode": mode, "count": COUNT, "bar": {k: bool(v) for k, v in bar.items()}, "runs": R, "sha256": sha}, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
