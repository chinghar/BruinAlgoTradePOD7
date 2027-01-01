"""Numbers in the tables and the main text of paper.tex against the logs in reports_quake/. Usage: python paper5/check.py"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; LOG = HERE.parent / "reports_quake"; tex = (HERE / "paper.tex").read_text(); flat = re.sub(r"\s+", " ", tex); bad, seen = [], 0
num = lambda v, d=2: f"$-{abs(v):.{d}f}$" if round(v, d) < 0 else f"{abs(v):.{d}f}"


def has(s, n=1):
    """The text holds this statement, at least n times."""
    global seen; seen += 1
    if flat.count(re.sub(r"\s+", " ", s)) < n:
        bad.append(s)


row = lambda name, *v: has(f"{name} & " + " & ".join(v) + r" \\")
load = lambda f: json.load(open(LOG / f)); frame = lambda d: pd.DataFrame(d["data"], d["index"], pd.MultiIndex.from_tuples(map(tuple, d["columns"])) if isinstance(d["columns"][0], list) else d["columns"])
T = [json.loads(l) for l in open(LOG / "trials.jsonl")]; runs = lambda m: [t for t in T if t["mode"] == m]; V1, V2, R1, R2, H = runs("test")[0], runs("test2")[0], runs("repaired2")[0], runs("repaired2")[-1], runs("held2")[-1]
v, f, r, h = V1["results"], *({k.replace("fresh | ", "").replace("all US | ", ""): x for k, x in t["results"].items()} for t in (V2, R2, H)); L = r["LAW"]; assert len(runs("repaired2")) == 2 and len(runs("test2")) == 1 and all(V2["bar"].values()) and all(R2["bar"].values()) and all(H["bar"].values())
# main table
for n, need, c, k, d, u, last in (("Net Sharpe ratio", "1", "LAW", "sr", 2, 1, 1), ("Same, corrected for autocorrelation", "1", "LAW", "sr_lo", 2, 1, 0), ("Alpha, $t$-statistic", "2", "LAW", "t", 2, 1, 0), (r"Net return, first half, \% a year", "$>0$", "LAW", "early", 1, 100, 0), (r"Net return, second half, \% a year", "$>0$", "LAW", "late", 1, 100, 0), (r"Doubled costs: net return, \% a year", "$>0$", "LAW x2", "ret", 1, 100, 1), ("Deflated Sharpe Ratio", "0.95", "LAW", "dsr", 3, 1, 0), ("Europe alone: net Sharpe ratio", "$>0$", "Europe | LAW", "sr", 2, 1, 0), ("US others alone: net Sharpe ratio", "$>0$", "others | LAW", "sr", 2, 1, 1), ("Plain rival: net Sharpe ratio", "below", "PLAIN", "sr", 2, 1, 0), ("Known rival: net Sharpe ratio", "below", "KNOWN", "sr", 2, 1, 1), ("Full half-spread: net Sharpe ratio", "", "LAW full spread", "sr", 2, 1, 1), ("Doubled costs: net Sharpe ratio", "", "LAW x2", "sr", 2, 1, 1), (r"Net return, \% a year", "", "LAW", "ret", 1, 100, 1), (r"Volatility, \% a year", "", "LAW", "vol", 1, 100, 1), (r"Largest loss from a peak, \%", "", "LAW", "maxdd", 1, 100, 1), ("Names traded a day", "", "LAW", "n", 0, 1, 1)):
    has(re.sub(r" +", " ", f"{n} & {need} & {num(f[c][k] * u, d)} & {num(r[c][k] * u, d)} & {num(h[c][k] * u, d) if last else ''} \\\\"))
# main text
has(f"earns a net Sharpe ratio of {L['sr']:.2f} in 2013--2024", 2); has(f"or {L['sr_lo']:.2f} after correction for autocorrelation, with an alpha $t$-statistic of {L['t']:.1f}"); has(rf"At doubled trading costs it still earns {r['LAW x2']['ret'] * 100:.1f}\% a year"); has(f"January to August 2025, gave {h['LAW']['sr']:.2f}")
has(f"reached a net Sharpe ratio of {v['LAW']['sr']:.2f} with an alpha $t$-statistic of {v['LAW']['t']:.1f}, but it lost {-v['LAW x2']['ret'] * 100:.1f}\\% a year at doubled costs"); has(f"the net Sharpe ratio was {R1['results']['fresh | LAW']['sr']:.2f}"); assert L["sr"] < min(f["LAW"]["sr"], R1["results"]["fresh | LAW"]["sr"])
has(rf"the return is {L['ret'] * 50:.1f}\% a year at a volatility of {L['vol'] * 50:.1f}\%"); has(f"reaches {r['PLAIN']['sr']:.2f}. The known rival"); has(f"predictors, reaches {r['KNOWN']['sr']:.2f}"); has(f"a net Sharpe ratio of {r['US common | LAW']['sr']:.2f} under the same rule"); has(f"corrected Sharpe ratio is {r['LAW full spread']['sr_lo']:.2f}, at doubled costs {r['LAW x2']['sr_lo']:.2f}")
net = {m: pd.read_csv(LOG / f"net2_{m}.csv", index_col=0, parse_dates=True) for m in ("test", "repaired", "held")}; y = net["repaired"]["fresh LAW"]; y = y.groupby(y.index.year).sum() * 100; assert (y > 0).all() and len(y) == 12; has(rf"only {y[2023]:.1f}\% in 2023 and {y[2024]:.1f}\% in 2024"); w = net["test"]["fresh LAW"]; has(rf"a return of {w[w.index.year == 2017].sum() * 100:.0f}\% in 2017")
x = net["held"]["all US LAW"] * 100; assert len(x) == 8 and x.idxmax() == pd.Timestamp("2025-02-21"); has(f"February 2025 alone brought {x.max():.1f} of the {x.sum():.1f} points"); z = pd.read_csv(LOG / "net2_held_first.csv", index_col=0)["all US LAW"] * 100; assert len(z) == 9 and np.allclose(z.iloc[:8], x); has(rf"September 2025, which we had not registered. It was a gain of {z.iloc[-1]:.1f}\%")
# constants
for n, k in (("Energy budget", "budget"), ("Shock memory", "shock memory"), ("Report due", "quake due"), ("No report due", "none due"), ("Fall of the past month", "fall"), ("Distance in the past year", "far")):
    row(n, *(num(R2["constants"][str(a)][k], 3) for a in (2013, 2018, 2024)), num(H["constants"]["2025"][k], 3))
has(f"from {R2['constants']['2013']['budget']:.3f} to {H['constants']['2025']['budget']:.3f} in twelve years")
# sizes of the samples
q = (LOG / "repaired2.log").read_text(); s, m = ([float(a) for a in re.search(rf"^{k} +(.+)$", q, re.M)[1].split()] for k in ("straddles", "names")); has(f"{m[0]:,.0f} US common stocks with {s[0] / 1e6:.1f} million straddles"); has(f"{m[1]:.0f} stocks from Europe"); has(f"and {m[2]:,.0f} US securities that are not common stocks")
g = re.findall(r"^\d +(\d+) +\S+ +\S+ +(\d+)$", (LOG / "rebuild2.log").read_text(), re.M); has(f"We rebuilt {sum(int(a) for a, _ in g)} random straddles"); has(f"{sum(int(a) - int(b) for a, b in g)} agree")
g = (LOG / "data2.log").read_text(); u = re.findall(r"gross points ([\d.]+);.*?beyond 5%: ([\d.]+)% of", g); v2 = re.search(r"in Compustat ([\d.]+)%, points ([\d.]+)", g); has(rf"for {u[0][1]}\% of the European straddles and {u[1][1]}\% of the others"); has(rf"For {v2[1]}\% of the European straddles the path"); has(f"These brought {v2[2]} of the {float(u[0][0]):.0f} gross points from Europe")
# claims
A, B, E, O, B1 = ({k: frame(p[k]) for k in ("response", "halves", "cooling")} for p in (load("physics_test.json")["2013-2024"], *(load("physics2_repaired.json")[k] for k in ("fresh", "Europe", "others")), load("physics2_repaired_first.json")["fresh"])); two = lambda b, t, d=3, u=1: f"{num(b * u, d)} ({num(t, 1)})"; pair = lambda X, i, c: two(X.loc[i, (c, "b")], X.loc[i, (c, "t")])
for n, k, i, c, o in (("Opposite halves: change in heat", "halves", "heat change", "together", ""), ("Opposite halves: change in squares", "halves", "squares change", "together", "just holds"), ("Release: shock memory, priced", "response", "shock memory", "priced", ""), ("Release: shock memory, realised", "response", "shock memory", "comes", "holds")):
    has(re.sub(r" +", " ", f"{n} & {pair(A[k], i, c)} & {pair(B[k], i, c)} & {o} \\\\"))
c, a = B["cooling"], A["cooling"]; cool = lambda x, b: two(x.straddle[b], x.t[b], 1, 100); has(re.sub(r" +", " ", rf"Cooling: days 4 and 5, \% & {cool(a, '4-5')} & {cool(c, '4-5')} & \\")); has(rf"Cooling: days 11 to 21, \% & {cool(a, '11-21')} & {cool(c, '11-21')} & holds \\"); has(rf"Calm: no shock in 250 days, \% & {cool(a, 'none in 250')} & {cool(c, 'none in 250')} & too weak \\")
t = lambda X, i: X["halves"].loc[i, ("together", "b")]; has(f"because of Europe ({num(t(E, 'heat change'), 3)} and {num(t(E, 'squares change'), 3)})"); has(f"only {num(t(B1, 'heat change'), 3)} and {num(t(B1, 'squares change'), 3)}, and neither was significant"); assert (B1["halves"]["together"]["t"].abs() < 2).all() and (O["halves"]["together"]["t"].abs() < 1).all() and (B["halves"]["together"]["t"].abs() > 2).all(); assert round(-c.straddle["0-1"] * 100) == 6
# curves
d = load("collapse2.json"); J, X = d["joint"], d["joint excess"]; has(rf"a depth of {J['depth'] * 100:.1f}\%, a time constant of {J['days']:.0f} (standard error {J['days_se']:.0f}) trading days and a level of {J['level'] * 100:.1f}\%"); has(f"all {J['points']:.0f} points with a chi-square of {J['chi2']:.0f} on {J['points'] - 3:.0f} degrees of freedom"); has(rf"volatility {X['depth'] * 100:.1f}\% ({X['depth_se'] * 100:.1f}) too high right after"); has(f"time constant of {X['days']:.0f} ({X['days_se']:.1f}) trading days to a level of zero"); assert abs(X["level"]) < X["level_se"]; has(rf"volatility {X['depth'] * 100:.1f}\% too high", 2); has(f"time constant of {X['days']:.0f} trading days", 2)
has(f"gone after about {round(J['days'] * np.log(J['depth'] / J['level']) / 5) * 5:.0f} trading days"); assert d["2006-2012 all"]["chi2"] < 6 and d["2013-2024 all"]["chi2"] < 6          # one time constant for three markets, 2 degrees of freedom
# attacks
K, log = load("attacks2.json"), (LOG / "attacks2.log").read_text()
for n, k in (("As tested", "whole law"), ("Without the energy budget", "without budget"), ("Without the shock memory", "without shock memory"), ("Without the distance in the past year", "without far"), ("One more day of delay", "one more day of delay"), (r"Commission of \$1.30 a straddle", "commission of 1.30 a straddle"), ("No dividend before expiry", "no dividend during life"), ("Without the ten best names", "without the ten best names"), ("No shock in the past 21 days", "no shock in the past 21 days"), ("Open interest in both legs", "open interest in both legs"), ("Open interest of 100 contracts in both legs", "open interest of 100 in both legs"), ("Both legs traded that day", "both legs traded that day")):
    row(n, *(num(K[k][c]) for c in ("main", "full", "doubled")))
has(f"({K['without report terms']['main']:.2f} without them)"); has(f"nothing after costs ({K['shock memory alone']['main']:.2f})"); has(f"100 contracts, the net Sharpe ratio is {K['open interest of 100 in both legs']['main']:.2f}"); assert K["open interest of 100 in both legs"]["main"] < L["sr"] / 2 and K["forecasts dealt at random within the day, ten deals"]["main"] < 0
g = re.search(r"'long': ([\d.]+), 'short': ([\d.]+)", log); has(rf"Sold straddles earn {g[2]}\% a year before costs and bought ones {g[1]}\%"); g = re.search(r"with no trade that day ([\d.]+)", log); has(rf"For {float(g[1]) * 100:.0f}\% of the premium"); g = re.search(r"day \{0.5: ([\d.]+).*?any \{0.5: [\d.]+, 0.9: ([\d.]+)\}", log); assert 1 < float(g[1]) < 2 and float(g[2]) > .25
# LaTeX: braces, environments, references
t = re.sub(r"(?<!\\)%.*", "", tex); assert t.count("{") - t.count(r"\{") == t.count("}") - t.count(r"\}"), "braces"; assert sorted(re.findall(r"\\begin\{(\w+\*?)\}", t)) == sorted(re.findall(r"\\end\{(\w+\*?)\}", t)), "environments"; assert set(re.findall(r"\\ref\{([^}]*)\}", t)) <= set(re.findall(r"\\label\{([^}]*)\}", t)), "labels"; cites = {k for c in re.findall(r"\\cite[pt]\{([^}]*)\}", t) for k in c.split(",")}; bib = set(re.findall(r"\\bibitem\[[^]]*\]\{([^}]*)\}", t)); assert cites == bib, cites ^ bib
print(seen, "statements checked;", len(bad), "not found"); [print("  MISSING |", s) for s in bad]; raise SystemExit(bool(bad))
