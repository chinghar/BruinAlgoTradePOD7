"""Figures of the paper, drawn from the run logs in reports_quake/. Usage: python paper5/figures.py"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; LOG = HERE.parent / "reports_quake"
INK, SOFT, GRID, BLUE, ORANGE, AQUA, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894", "#8c8c8c"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 1.8, "svg.fonttype": "path", "svg.hashsalt": "paper5"})


def save(f, name):
    for e in ("pdf", "svg"):
        f.savefig(HERE / f"{name}.{e}", bbox_inches="tight", metadata={"CreationDate": None} if e == "pdf" else {"Date": None})
    f.savefig(HERE / f"{name}.png", dpi=130, bbox_inches="tight"); plt.close(f)


def cooling():
    d = json.load(open(LOG / "collapse2.json")); f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": .26}); u = np.linspace(0, 55, 200)
    for i, (nm, c, m) in enumerate((("US common", BLUE, "o"), ("Europe", ORANGE, "s"), ("US others", AQUA, "^"))):
        for j, (p, face) in enumerate((("2006-2012", "white"), ("2013-2024", c))):
            x = pd.DataFrame(d[f"{p} {nm}"]["days"]); k = dict(fmt=m, color=c, mfc=face, mec=c, ms=4, lw=.8, elinewidth=.7, label=f"{nm}, {p.replace('-', '–')}"); a.errorbar(x.x + .25 * (i - 1), x.straddle * 100, x["se straddle"] * 100, **k); b.errorbar(x.x + .25 * (i - 1), x.excess * 100, x["se excess"] * 100, **k)
    J, E = d["joint"], d["joint excess"]; a.plot(u, (J["level"] - J["depth"] * np.exp(-u / J["days"])) * 100, color=INK, lw=1.3, label="one curve for all"); b.plot(u, (E["depth"] * np.exp(-u / E["days"]) - E["level"]) * 100, color=INK, lw=1.3)
    a.set_title("Straddle return against the day's average, %", fontsize=9, loc="left"); b.set_title("Priced less realised volatility, %", fontsize=9, loc="left")
    for x in (a, b):
        x.set_xlabel("Trading days since the shock"); x.axhline(0, color=SOFT, lw=.8)
    f.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.16)); save(f, "fig_cooling")


def growth():
    r, w = (pd.read_csv(LOG / f"net2_{m}.csv", index_col=0, parse_dates=True) for m in ("repaired", "test")); f, a = plt.subplots(figsize=(7.2, 2.9))
    for s, c, l, t in ((r["fresh LAW"], BLUE, "-", "costs as assumed"), (r["fresh LAW full spread"], AQUA, "-", "full half-spread"), (r["fresh LAW x2"], ORANGE, "-", "doubled costs"), (w["fresh LAW"], GRAY, ":", "first run, wrong prices in Europe")):
        x = s.cumsum() * 100; a.plot(x.index, x, color=c, ls=l, lw=1.6 if l == "-" else 1.2); a.annotate(f"{t}: {x.iloc[-1]:.0f}", (x.index[-1], x.iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=c if l == "-" else SOFT)
    a.set_title("Sum of net returns on the capital of one cycle, %", fontsize=9, loc="left"); a.set_xlim(pd.Timestamp("2013-01-01"), pd.Timestamp("2029-06-30")); a.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2013, 2026, 2)]), range(2013, 2026, 2)); save(f, "fig_growth")


if __name__ == "__main__":
    cooling(); growth()
