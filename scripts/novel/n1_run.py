"""N1 real-data test: purity-gated travelling-wave follower trade vs time-domain lead-lag and reversal benchmarks."""
import json
import sys

import numpy as np
import pandas as pd

from netspec.edge import bt
from netspec.novel import evalx, nets, prep, spec

K, NSHUF, MAXD = 7, 49, 10
d = prep.load()
E, R, F = d["E"], d["Ru"], d["F"]
N = nets.load()
dates = E.index
rng = np.random.default_rng(7)
months = sorted(N)
recs = []  # per network-month spectral facts
for m in months:
    pos = dates.get_loc(m)
    for g, mc in N[m]:
        X = E.iloc[pos - 251:pos + 1][list(g)].fillna(0.0).values.astype(float)
        X = X - X.mean(0)
        w, S = spec.spectra(X, K)
        j, P = spec.pick(w, S)
        nul = spec.null_purity(X, K, NSHUF, rng)
        L, a, share = spec.lags(S[j], w[j])
        # time-domain benchmark: lagged cross-correlations corr(e_i(t), e_j(t-dd)), dd = 1..MAXD
        Z = (X - X.mean(0)) / X.std(0)
        cc = np.stack([Z[dd:].T @ Z[:-dd] / (len(Z) - dd) for dd in range(1, MAXD + 1)])  # dd, i, j
        recs.append(dict(m=m, g=g, P=P, pct=float((nul < P).mean()), w=float(w[j]), L=L, a=a, cc=cc))
    print(m.date(), len(recs), file=sys.stderr) if m.month == 12 else None

pct = np.array([r["pct"] for r in recs])
diag = dict(n_netmonths=len(recs), frac_above_null95=float((pct >= 0.95).mean()), frac_above_null99=float((pct >= 0.99).mean()),
            mean_P=float(np.mean([r["P"] for r in recs])),
            frac_pairs_lag_ge2=float(np.mean([(np.abs(r["L"]) >= 1.5).mean() for r in recs])))
print("diag", diag)

cols = E.columns
Ev = E.fillna(0.0)


def book(kind, gate, h):
    """h = 1 + execution lag: leader moves at t+h-d (<= t) predict follower at t+h."""
    W = pd.DataFrame(0.0, index=dates, columns=cols)
    for r in recs:
        if gate is not None and r["pct"] < gate:
            continue
        pos = dates.get_loc(r["m"])
        nxt = dates[pos + 1:pos + 24]
        nxt = nxt[nxt.to_period("M") == (r["m"] + pd.offsets.MonthEnd(1)).to_period("M")]
        if len(nxt) == 0:
            continue
        g = list(r["g"])
        n = len(g)
        f = np.zeros((len(nxt), n))
        for i in range(n):
            for jj in range(n):
                if i == jj:
                    continue
                if kind == "spec":
                    dd = int(round(r["L"][i, jj]))
                    if dd < h or dd > MAXD:
                        continue
                    k = r["a"][i] / r["a"][jj]
                elif kind == "xcorr":
                    cj = r["cc"][h - 1:, i, jj]
                    b = int(np.argmax(cj))
                    if cj[b] < 2.5 / np.sqrt(252):
                        continue
                    dd, k = h + b, cj[b]
                src = dates[[dates.get_loc(t) + h - dd for t in nxt]]
                f[:, i] += k * Ev.loc[src, g[jj]].values
        if kind == "rev":
            idx = [dates.get_loc(t) for t in nxt]
            f = -np.stack([Ev.iloc[p - 4:p + 1][g].sum().values for p in idx])
        f = f - f.mean(1, keepdims=True)
        sc = np.abs(f).sum(1, keepdims=True)
        f = np.divide(f, sc, out=np.zeros_like(f), where=sc > 0)
        W.loc[nxt, g] += f
    return evalx.norm_gross(W)


out = {}
for kind, gate in [("spec", 0.95), ("spec", 0.99), ("spec", None), ("xcorr", None), ("rev", None)]:
    W = book(kind, gate, h=2)
    out[f"{kind}_{gate}"] = evalx.summary(W, R, F, f"{kind} gate={gate}")
bt.log(dict(id="N1", family="N1 spectral density matrix", desc="purity-gated phase-lag follower trade; K=7, periods 5-40, 49 day-shuffles; "
            "benchmarks: time-domain xcorr lead-lag, 5d reversal within same networks", n_configs=5, diag=diag, results=out))
json.dump(dict(diag=diag, results=out), open("reports_v2/n1_result.json", "w"), indent=1, default=float)
