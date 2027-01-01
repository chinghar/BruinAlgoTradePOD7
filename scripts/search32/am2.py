"""Who drives the one-day following effect on national futures? By contract, without the thin ones, with a cost for each contract, and a clock check: a future settled minutes earlier than the others must 'follow' them."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): from am1 import signal, s, C, R
from lx2 import R as F, O
cost = pd.Series({"ESTX50": 1.5, "DAX": 1.5, "CAC": 1.5, "FTSE": 1.5, "AEX": 2.5, "OMX": 2.5, "SMI": 2, "IBEX": 2.5, "MIB": 2.5, "BEL": 6, "HEX": 10, "MDAX": 4, "TECDAX": 6}) * 1e-4; P = (("2007", "2008"), ("2009", "2010"), ("2011", "2012"))
def run(C, h=1, mem=750, lag=0, a="2007", cuts=P, kind="odd"):
    x = signal(C, h, mem, kind); X = C.sub(C.mean(axis=1), axis=0); sd = X.rolling(60, min_periods=30).std(); x = x.sub(x.mean(axis=1), axis=0); w = (x.div(x.abs().mean(axis=1).rolling(250, min_periods=60).mean().shift(1), axis=0).clip(-3, 3) / sd).shift(lag); w = w.sub(w.mean(axis=1), axis=0) * .01 / x.shape[1]; G = (w.shift(1) * X)[a:]; K = (w.diff().abs() * cost.reindex(C.columns).fillna(2e-4)).shift(1)[a:]; g, n = G.sum(axis=1), G.sum(axis=1) - K.sum(axis=1); return g, n, G, K
T = F["2006-01":]; sets = {"all 13": list(cost.index), "without MDAX, TECDAX": [c for c in cost.index if "DAX" != c[-3:] or c == "DAX"], "nine liquid": ["ESTX50", "DAX", "CAC", "FTSE", "AEX", "OMX", "SMI", "IBEX", "MIB"], "five largest": ["ESTX50", "DAX", "CAC", "FTSE", "SMI"]}
for nm, c in sets.items():
    for mem in (250, 500): g, n, G, K = run(T[c], mem=mem); print(f"{nm:22s} memory {mem}: gross {s(g):+.2f} net {s(n):+.2f} [" + " ".join(f"{s(n[u:v]):+.1f}" for u, v in P) + f"] one close later gross {s(run(T[c], mem=mem, lag=1)[0]):+.2f}", "| share of gain", (G.sum() / G.sum().sum()).round(2).to_dict())
Z = (T / T.rolling(60, min_periods=30).std()).clip(-5, 5); m = Z["2007":][sets["nine liquid"]].mean(axis=1); m /= m.std(); X = Z.sub(Z[sets["nine liquid"]].mean(axis=1), axis=0)["2007":]; spx = pd.read_parquet(O + "spx.parquet").set_index("date").r.reindex(T.index).fillna(0)["2007":]; spx /= spx.std(); rows = {}
for c in cost.index:
    y = X[c]; k = y.notna() & m.shift(1).notna(); f = lambda q: (lambda r: f"{r:+.3f} ({r * k.sum() ** .5:+.1f})")(np.corrcoef(y[k], q[k])[0, 1]); raw = T[c]["2007":] / T[c]["2007":].std(); A = np.c_[spx, spx.shift(1).fillna(0)]; kk = raw.notna(); b = np.linalg.lstsq(A[kk], raw[kk], rcond=None)[0]; rows[c] = {"follows market of yesterday": f(m.shift(1)), "follows S&P of yesterday": f(spx.shift(1)), "S&P today": round(b[0], 2), "S&P yesterday": round(b[1], 2), "share of US day caught the same day": round(b[0] / (b[0] + b[1]), 2)}
print(pd.DataFrame(rows).T.to_string())
