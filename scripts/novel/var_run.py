"""N2 (probability current), N4 (Hodge curl gate), N5 (non-normal growth) on the same monthly networks.

Formation at month end m: the last WIN days of residuals, non-overlapping k-day sums ending at m, standardised.
Trading in month m+1, each day t: x_t = last k-day residual sum / formation sd; forecast f = M x_t;
network book = demeaned f scaled to gross 1; all books summed, total gross 2. Execution lag 1 (and 2)."""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from netspec.edge import bt
from netspec.novel import evalx, nets, netvar, prep

k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
HOLD = int(sys.argv[2]) if len(sys.argv) > 2 else 1  # rebalance every HOLD days (weights held in between)
WIN = 504
d = prep.load()
E, R, F = d["E"], d["Ru"], d["F"]
N = nets.load()
dates = E.index
Ev = E.fillna(0.0)
Xk = Ev.rolling(k).sum()
cut = stats.chi2.ppf(0.95, 15)
kinds = ["N2_gate", "N2_all", "levy", "var_full", "N4_grad_lowcurl", "N4_grad_all", "rowsum_levy", "N5_gate", "N5_all", "rev"]
W = {kd: np.zeros((len(dates), len(E.columns))) for kd in kinds}
colpos = {c: i for i, c in enumerate(E.columns)}
diag = []
for m in sorted(N):
    pos = dates.get_loc(m)
    if pos + 1 < WIN:
        continue
    nxt = np.where((dates > m) & (dates.to_period("M") == (m + pd.offsets.MonthEnd(1)).to_period("M")))[0]
    if len(nxt) == 0:
        continue
    for g, mc in N[m]:
        g = list(g)
        blk = Ev.iloc[pos + 1 - WIN:pos + 1][g].values
        blk = blk[len(blk) % k:].reshape(-1, k, len(g)).sum(1)
        sd = blk.std(0)
        f = netvar.fit(blk / sd)
        s, G, curl = netvar.hodge(f["Q"])
        nn = netvar.nonnormal(f["A"])
        diag.append(dict(EP=f["EP"], curl=curl, rho=nn["rho"], react=nn["react"], gmax=nn["gmax"]))
        x = Xk.iloc[nxt][g].values / sd  # days x n
        M = {"N2_gate": f["Q"] @ f["Si"] if f["EP"] > cut else None, "N2_all": f["Q"] @ f["Si"], "levy": f["Q"],
             "var_full": f["A"], "N4_grad_lowcurl": G if curl < 0.5 else None, "N4_grad_all": G,
             "rowsum_levy": f["Q"],  # identical to N4_grad_all up to scale on a complete graph (proved) - sanity check
             "N5_gate": np.outer(f["A"] @ nn["v1"], nn["v1"]) if (nn["gmax"] > 1 and nn["rho"] < 1) else None,
             "N5_all": np.outer(f["A"] @ nn["v1"], nn["v1"]), "rev": -np.eye(len(g))}
        cols = [colpos[c] for c in g]
        for kd, Mk in M.items():
            if Mk is None:
                continue
            fc = x @ Mk.T
            fc = fc - fc.mean(1, keepdims=True)
            sc = np.abs(fc).sum(1, keepdims=True)
            fc = np.divide(fc, sc, out=np.zeros_like(fc), where=sc > 0)
            W[kd][np.ix_(nxt, cols)] += fc
dg = pd.DataFrame(diag)
summ = dict(n=len(dg), EP_mean=float(dg.EP.mean()), EP_null_mean=15.0, frac_EP_gt95=float((dg.EP > cut).mean()),
            curl_mean=float(dg.curl.mean()), curl_null=2 / 3, frac_curl_lt_half=float((dg.curl < 0.5).mean()),
            frac_transient=float(((dg.gmax > 1) & (dg.rho < 1)).mean()), rho_med=float(dg.rho.median()))
print("diag", summ)
out = {}
for kd in kinds:
    Wd = pd.DataFrame(W[kd], index=dates, columns=E.columns)
    if HOLD > 1:
        Wd = Wd.where(pd.Series(np.arange(len(dates)) % HOLD == 0, index=dates), axis=0).ffill().fillna(0.0)
    Wd = evalx.norm_gross(Wd)
    out[kd] = evalx.summary(Wd, R, F, kd)
bt.log(dict(id=f"NVAR_k{k}_h{HOLD}", family="N2/N4/N5 VAR(1) on small networks", desc=f"k={k}-day blocks, WIN={WIN}, hold={HOLD}; books: {kinds}",
            n_configs=len(kinds), diag=summ, results=out))
json.dump(dict(diag=summ, results=out), open(f"reports_v2/nvar_k{k}_h{HOLD}_result.json", "w"), indent=1, default=float)
