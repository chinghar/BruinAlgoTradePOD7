"""Figures of the paper, drawn from the run logs in reports_kick/. Usage: python paper4/figures.py"""
import re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd

HERE = Path(__file__).resolve().parent; LOG = HERE.parent / "reports_kick"
INK, SOFT, GRID, BLUE, ORANGE, AQUA, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894", "#8c8c8c"
SPAN = {"test": "2013-2024 (test)", "last": "2025-2026 (held back)"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 1.8, "svg.fonttype": "path", "svg.hashsalt": "paper4"})


def save(f, name):
    for e in ("pdf", "svg"):
        f.savefig(HERE / f"{name}.{e}", bbox_inches="tight", metadata={"CreationDate": None} if e == "pdf" else {"Date": None})
    f.savefig(HERE / f"{name}.png", dpi=130, bbox_inches="tight"); plt.close(f)


def ring():
    d, y = pd.read_csv(LOG / "checks/ring.csv"), pd.read_csv(LOG / "checks/years.csv"); f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": .22})
    T = {"next open": "open", "next 13:00": "13:00", "close +1": "close", "close +2": "2nd\nclose", "close +3": "3rd\nclose", "close +5": "5th\nclose"}
    for i, (p, c, m) in enumerate((("2006-2012", GRAY, "o"), ("2013-2024", BLUE, "s"), ("2025-2026", ORANGE, "^"))):
        q = d[d.period == p].set_index("time").loc[list(T)]; x = [0] + [j + 1 + (i - 1) * .1 for j in range(len(T))]; a.errorbar(x, [100, *q.left * 100], yerr=[0, *q.se * 200], color=c, marker=m, ms=4.5, elinewidth=1, label=p)
    a.axhline(0, color=INK, lw=.9); a.set_xticks(range(len(T) + 1), ["auction", *T.values()], fontsize=8); a.set_ylabel("Share of the kick left, %"); a.set_title("After the auction", loc="left", fontsize=9, color=INK); f.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.1))
    
    for lo, hi, c, m in ((2006, 2012, GRAY, "o"), (2013, 2024, BLUE, "s"), (2025, 2026, ORANGE, "^")):
        q = y[y.year.between(lo, hi)]; b.errorbar(q.year, q.left * 100, yerr=q.se * 200, fmt=m, ms=4.5, color=c, elinewidth=1)
    b.axhline(0, color=INK, lw=.9); b.axhline(100, color=SOFT, lw=.9, ls=(0, (4, 3))); b.text(2006, 102, "nothing has come back", fontsize=8, va="bottom"); b.set_title("Left at the next close, by year", loc="left", fontsize=9, color=INK); b.set_xticks(range(2006, 2027, 4)); save(f, "fig_ring")


def growth():
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"width_ratios": [5, 1.6], "wspace": .2})
    for a, (p, title) in zip(ax, SPAN.items()):
        o = pd.read_csv(LOG / f"daily2_{p}.csv", index_col=0, parse_dates=True)
        for k, c, n in (("both FULL", BLUE, "Full model"), ("both PLAIN", AQUA, "Own kick only"), ("both FULL x2", ORANGE, "Full model, doubled costs")):
            y = 100 * o[k].cumsum(); a.plot(y.index, y, color=c, label=n); a.annotate(f"{y.iloc[-1]:.0f}%", (y.index[-1], y.iloc[-1]), xytext=(4, 4 if k == "both PLAIN" else -4 if k == "both FULL x2" else 0), textcoords="offset points", va="center", fontsize=8)
        a.axhline(0, color=SOFT, lw=.8); a.set_title(title, loc="left", fontsize=9, color=INK); a.xaxis.set_major_locator(matplotlib.dates.YearLocator(2 if p == "test" else 1)); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax[0].set_ylabel("Cumulative net return, %"); f.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.07), columnspacing=1.4, handlelength=1.6); save(f, "fig_growth")


def timing():
    f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": .22, "width_ratios": [1.5, 1]}); d = pd.concat([pd.read_csv(LOG / f"daily2_{p}.csv", index_col=0, parse_dates=True)["both FULL"] for p in SPAN]); y = d.groupby(d.index.year).sum() * 100
    a.bar(y.index, y, color=[ORANGE if k >= 2025 else BLUE for k in y.index], width=.7); a.axhline(0, color=INK, lw=.9); a.set_xticks(range(2013, 2027, 2)); a.set_ylabel("Net return, %"); a.set_title("Return by year (orange: held back)", loc="left", fontsize=9, color=INK); a.grid(axis="x", visible=False)
    for k, v in y.items():
        a.text(k, max(v, 0) + .3, f"{v:.1f}", ha="center", fontsize=7)
    q = re.findall(r"quotes of 15:59:(\d\d): net Sharpe ([\d.]+) daily, ([\d.]+) monthly", (LOG / "checks/delay_last.txt").read_text()); z = re.search(r"as tested: net Sharpe ([\d.]+) daily, ([\d.]+) monthly", (LOG / "checks/hedge_last.txt").read_text()); q.append(("50", z[1], z[2])); x = [60 - int(s) for s, *_ in q]
    b.plot(x, [float(v[1]) for v in q], color=BLUE, marker="o", ms=4.5, label="daily returns"); b.plot(x, [float(v[2]) for v in q], color=AQUA, marker="s", ms=4.5, label="monthly returns"); b.axhline(1, color=INK, lw=.9, ls=(0, (4, 3))); b.invert_xaxis(); b.set_ylim(0, 2); b.set_xlabel("Age of the quotes: seconds before 16:00"); b.set_ylabel("Net Sharpe"); b.set_title("Real quotes, 2025-2026", loc="left", fontsize=9, color=INK); b.legend(frameon=False, fontsize=8, loc="upper left"); save(f, "fig_timing")


if __name__ == "__main__":
    ring(); growth(); timing()
