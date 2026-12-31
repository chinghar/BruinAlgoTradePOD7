"""Figures of the paper, drawn from the run logs in reports_engine2/. Usage: python paper3/figures.py"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; LOG = HERE.parent / "reports_engine2"
INK, SOFT, GRID, BLUE, ORANGE, AQUA, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894", "#8c8c8c"
SPAN = {"test": "2020-2024 (test)", "last": "2025-2026 (held back)"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 1.8, "svg.fonttype": "path", "svg.hashsalt": "paper3"})


def save(f, name):
    for e in ("pdf", "svg"):
        f.savefig(HERE / f"{name}.{e}", bbox_inches="tight", metadata={"CreationDate": None} if e == "pdf" else {"Date": None})
    f.savefig(HERE / f"{name}.png", dpi=130, bbox_inches="tight"); plt.close(f)


def growth():
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"width_ratios": [5, 2], "wspace": .16})
    for a, (p, title) in zip(ax, SPAN.items()):
        o = pd.read_csv(LOG / f"{p}_daily.csv", index_col=0, parse_dates=True).net; d = pd.read_csv(LOG / f"capacity_daily_{p}.csv", index_col=0, parse_dates=True)
        for x, c, n in ((o * .10 / (o.std() * 252 ** .5), BLUE, "Flat 1.5 bps: the registered test"), (d["$1,000,000, linear"], ORANGE, "$1 million, linear impact"), (d["$1,000,000, NYSE large"], AQUA, "$1 million, square-root impact (NYSE large stocks)")):
            y = 100 * x.cumsum(); a.plot(y.index, y, color=c, label=n); a.annotate(f"{y.iloc[-1]:.0f}%", (y.index[-1], y.iloc[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
        a.axhline(0, color=SOFT, lw=.8); a.set_title(title, loc="left", fontsize=9, color=INK); a.xaxis.set_major_locator(matplotlib.dates.YearLocator()); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y")); a.set_xlim(pd.Timestamp("2019-12-20" if p == "test" else "2024-12-20"), pd.Timestamp("2025-01-20" if p == "test" else "2027-01-20"))
    ax[0].set_ylabel("Cumulative net return, %"); f.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.07), columnspacing=1.4, handlelength=1.6); save(f, "fig_growth")


def size():
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": .12})
    for a, (p, title) in zip(ax, SPAN.items()):
        d = pd.read_csv(LOG / f"capacity_{p}.csv", index_col=0); x = [float(s.strip("$").replace(",", "")) for s in d.index]
        for k, c, m, n in (("none", GRAY, "o", "No impact"), ("linear", BLUE, "s", "Linear"), ("NYSE large", ORANGE, "^", "Square root, NYSE large stocks"), ("square root, central", AQUA, "D", "Square root, rule fixed in advance")):
            a.plot(x, d[k], color=c, marker=m, ms=4.5, label=n)
        a.axhline(1, color=INK, lw=.9, ls=(0, (4, 3))); a.set_xscale("log"); a.set_ylim(-6, 3); a.set_title(title, loc="left", fontsize=9, color=INK); a.set_xlabel("Capital of the book"); a.set_xticks([1e5, 1e6, 1e7, 5e7], ["$100k", "$1m", "$10m", "$50m"]); a.minorticks_off()
    ax[0].text(5e7, 1.08, "needed: 1", ha="right", va="bottom", fontsize=8); ax[0].set_ylabel("Net Sharpe (lower of daily and monthly)"); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.1), columnspacing=1.4, handlelength=1.6); save(f, "fig_size")


if __name__ == "__main__":
    growth(); size()
