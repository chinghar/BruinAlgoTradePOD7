"""Every number in the tables and the main text of paper.tex against the logs. Usage: python paper3/check.py"""
import json, pickle, re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; LOG = HERE.parent / "reports_engine2"; tex = (HERE / "paper.tex").read_text(); flat = re.sub(r"\s+", " ", tex.replace("$-$", "-").replace("{,}", ","))
num = lambda v, d=2: (f"$-{abs(v):.{d}f}$" if round(v, d) < 0 else f"{abs(v):.{d}f}"); bad, seen = [], 0


def has(s, where=""):
    global seen; seen += 1
    if re.sub(r"\s+", " ", s) not in flat:
        bad.append((where, s))


row = lambda name, *v: has(f"{name} & " + " & ".join(v) + r" \\", name)
T = [json.loads(l) for l in open(LOG / "trials.jsonl")]; full = {m: next(d for d in T if d["mode"] == "abroad " + m) for m in ("test", "last")}; a, b = (full[m]["results"] for m in ("test", "last")); A, B, s, z = a["FULL"], b["FULL"], a["FULL stress"], b["FULL stress"]
# table: outcome
two = lambda name, need, k, d=2, u=1, x=A, y=B: row(name, need, num(x[k] * u, d), num(y[k] * u, d))
two("Net Sharpe, daily returns", "1", "sr"); two("Net Sharpe, monthly returns", "1", "sr_month"); row("Net Sharpe, corrected for autocorrelation", "1", num(A["sr_lo"]), "not used"); has(rf"Alpha, \% a year & & {num(A['alpha'] * 100, 1)} & {num(B['alpha'] * 100, 1)} \\")
two("Alpha, $t$-statistic", "2", "t"); two(r"Net return, first part, \% a year", "$>0$", "early", 1, 100); two(r"Net return, second part, \% a year", "$>0$", "late", 1, 100); two("Doubled costs: net Sharpe, daily", "$>0$", "sr", x=s, y=z); two("Doubled costs: net Sharpe, monthly", "$>0$", "sr_month", x=s, y=z); row("Deflated Sharpe Ratio", "0.95", num(full["test"]["dsr"]), num(full["last"]["dsr"]))
has(rf"Largest loss from a peak, \% & & {num(A['maxdd'] * 100, 1)} & {num(B['maxdd'] * 100, 1)} \\"); has(rf"Traded per day, multiple of capital & & {num(A['to'])} & {num(B['to'])} \\"); has(rf"Gross positions, multiple of capital & & {num(A['lev'], 1)} & {num(B['lev'], 1)} \\"); has(f"the Sharpe ratio is {A['gross']:.2f} in 2020--2024"); has(f"{A['night']:.2f} for the night book against {A['day']:.2f}")
row("2020--2024", *(num(a[m]["sr"]) for m in ("JPN", "AUS", "CAN", "EUR"))); row("2025--2026", *(num(b[m]["sr"]) for m in ("JPN", "AUS", "CAN", "EUR")))
# table: years, breakeven and flat costs, from the daily files
Y, sh = {}, lambda v, n=252: v.mean() / v.std() * n ** .5; F = {m: pd.read_csv(LOG / f"{m}_daily.csv", index_col=0, parse_dates=True) for m in ("test", "last")}
for o in F.values():
    k = .10 / (o.net.std() * 252 ** .5)
    for y, g in o.groupby(o.index.year):
        Y[y] = g.net.sum() * k * 100, sh(g.net), g.gross.sum() / g.to.sum() * 1e4
for i, (n, d) in enumerate(((r"Net return, \%", 1), ("Net Sharpe, daily", 2), ("Gross gain per dollar traded, bps", 2))):
    row(n, *(num(Y[y][i], d) for y in range(2020, 2027)))
for m, n in (("test", "2020--2024"), ("last", "2025--2026")):
    o = F[m]; row(n, *(num(sh(o.gross - o.borrow * 2 - c / 1e4 * o.to)) for c in (3, 4, 5, 6, 7.5))); has(f"{(o.gross - o.borrow * 2).sum() / o.to.sum() * 1e4:.2f}", "breakeven " + m); has(num(sh(o.gross - o.borrow * 6 - 1.5e-4 * o.to)), "3% borrow " + m)
o = F["test"]; w = (o.gross - o.borrow * 2 - 5e-4 * o.to).groupby(o.index.year).sum(); assert sorted(w[w < 0].index) == [2022, 2024], w; b_ = {q[0]: q[3] for q in pickle.load(open(LOG / "test_markets.pkl", "rb"))}
assert sum(v < 0 for c in b_.values() for v in c["night"][:5]) == 1 and all(v < 0 for c in b_.values() for v in c["night"][6:9]) and all(c["night"][5] > 0 for c in b_.values()), "signs of the coefficients"
assert all(abs(f.netnight.mean() / f.lev.mean()) < .01 and abs(f.netday.mean() / f.levday.mean()) < .01 for f in F.values()), "neutrality"
o = F["test"]; has(f"for the test period is {sh(o.net['2021':]):.2f}"); x = o.net.sort_values()[::-1]; has(rf"bring {x[:10].sum() / x.sum() * 100:.1f}\% of the profit"); has(f"about {round(o.held.mean(), -1):,.0f} names")
# table: design
D = [d for d in T if d["mode"].startswith("design US")]; g = lambda told, H, ch: next(d["results"]["2013-2024"] for d in D if (d.get("told", 3.0), d["H"], tuple(d.get("charged", (1.5, .005)))) == (told, H, ch)); N, S2 = (1.5, .005), (3.0, .01); p2 = lambda r: [num(r["sr"]), num(r["sr_month"])]
for n, h, r, q in (("3 bps", "1 year", g(3.0, 1, N), None), ("3 bps", "3 years", g(3.0, 3, N), None), ("3 bps", "10 years", g(3.0, 10, N), g(3.0, 10, S2)), ("5 bps", "10 years", None, g(5.0, 10, S2)), ("8 bps", "10 years", g(8.0, 10, N), g(8.0, 10, S2)), ("8 bps, no peers", "10 years", g(8.0, 0, N), g(8.0, 0, S2))):
    row(n, h, *(p2(r) + [num(r["t"])] if r else ["--"] * 3), *(p2(q) if q else ["--"] * 2))
# table: rebuild
Z = {m: {q[0]: q[1]["FULL"].net for q in pickle.load(open(LOG / f"{m}_markets.pkl", "rb"))} for m in F}; mo = lambda v: sh(v.groupby(v.index + pd.offsets.MonthEnd(0)).sum(), 12); R = lambda m, *w: pd.concat([pickle.load(open(HERE.parent / f"data/v2/raw/engine/rebuild/{'_'.join([m, c, *w])}.pkl", "rb"))["daily"].net for c in Z[m]]).groupby(level=0).sum(); pair = lambda v: f"{num(sh(v))} / {num(mo(v))}"; O = {m: pd.concat(Z[m].values()).groupby(level=0).sum() for m in F}; P = {m: R(m) for m in F}
row("Original", *(pair(O[m]) for m in F)); row("Second program", *(pair(P[m]) for m in F)); row("Correlation of daily net returns", *(f"{np.corrcoef(O[m].reindex(P[m].index), P[m])[0, 1]:.4f}" for m in F))
for n, w in (("(a) orders fixed before the auction", ["orders"]), ("(b) listing from earlier volume only", ["listing"]), (r"(c) 30\% loss when prices stop", ["stops"]), ("(a), (b) and (c) together", ["listing", "orders", "stops"])):
    row(n, *(pair(R(m, *w)) for m in F))
# tables: realistic costs, size of the book
C = {m: pd.read_csv(LOG / f"costs_{m}.csv").set_index(["case", "capital"]) for m in F}
for c in ("light", "central", "harsh"):
    for k in (10, 50):
        row(c.title(), rf"\${k} million", *(num(C[m].loc[(c, k), "per_trade_bps"], 1) for m in F), *(num(C[m].loc[(c, k), "sr"], 1) for m in F))
for m in F:
    v = C[m].loc[[(c, k) for c in ("light", "central", "harsh") for k in (10, 50)], ["sr", "JPN", "AUS", "CAN", "EUR"]]; assert (v < 0).all().all(), "a market is not negative"
q = {m: pd.read_csv(LOG / f"capacity_{m}.csv", index_col=0) for m in F}; strict = {m: pd.read_csv(LOG / f"capacity_{m}_listing_orders_stops.csv", index_col=0) for m in F}; root = ["square root, light", "square root, central", "NYSE large", "NYSE small", "Nasdaq large"]
for m in F:
    for i, n in (("$100,000", r"\$100 thousand"), ("$300,000", r"\$300 thousand"), ("$1,000,000", r"\$1 million"), ("$3,000,000", r"\$3 million"), ("$10,000,000", r"\$10 million"), ("$50,000,000", r"\$50 million")):
        row(n, *(num(q[m].loc[i, c]) for c in ("none", "linear", "NYSE large", "NYSE small", "Nasdaq large", "square root, central")))
assert max(d[root].max().max() for d in q.values()) < 1 and max(d[root].max().max() for d in strict.values()) < 1 and all((d.loc["$300,000":"$3,000,000", "linear"] > 1).all() for d in q.values())
assert q["test"]["NYSE large"].idxmax() == "$300,000" and q["last"]["NYSE large"].idxmax() == "$500,000"; has(rf"{q['test']['NYSE large'].max():.2f} at \$300 thousand in 2020--2024 and {q['last']['NYSE large'].max():.2f} at \$500 thousand in 2025--2026"); has(f"the best values are {num(strict['test']['NYSE large'].max())} and {num(strict['last']['NYSE large'].max())}"); has(rf"the ratio at \$1 million is {strict['test'].loc['$1,000,000', 'linear']:.2f} in 2020--2024 and {strict['last'].loc['$1,000,000', 'linear']:.2f} in 2025--2026")
# LaTeX: braces, environments, references
t = re.sub(r"(?<!\\)%.*", "", tex); assert t.count("{") - t.count(r"\{") == t.count("}") - t.count(r"\}"), "braces"; assert re.findall(r"\\begin\{(\w+\*?)\}", t).__len__() == re.findall(r"\\end\{(\w+\*?)\}", t).__len__(), "environments"; assert set(re.findall(r"\\ref\{([^}]*)\}", t)) <= set(re.findall(r"\\label\{([^}]*)\}", t)), "labels"; cites = {k for c in re.findall(r"\\cite[pt]\{([^}]*)\}", t) for k in c.split(",")}; bib = set(re.findall(r"\\bibitem\[[^]]*\]\{([^}]*)\}", t)); assert cites == bib, cites ^ bib
print(seen, "statements checked;", len(bad), "not found"); [print("  MISSING", w, "|", s) for w, s in bad]
