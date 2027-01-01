"""Two forces: torque (volume x arm) minus pull to the centre of mass. Is the result a plateau in friction time, weights and band? Peek version on daily files, 2005-2012."""
import io, contextlib, openbk
with contextlib.redirect_stdout(io.StringIO()): from openbk import *; import path as PT
tq, z2, std = PT.tq, PT.z2, PT.std; oneline = lambda o: f"{s_(o.net):5.2f}/{round(bt.sharpe(o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(), 12), 2):5.2f} (gross {s_(o.gross):4.2f}, to {o.to.mean():.2f}, worst year {min(s_(x.net) for _, x in o.groupby(o.index.year)):5.2f})"
A = {h: std(decay(tq, h)) for h in (5, 10, 20)}; B = {h: std(decay(z2, h)) for h in (5, 10, 20)}; A1 = {h: std(decay(z1 * 1.0, h)) for h in (10,)} if (z1 := PT.z1) is not None else {}
print("net daily/monthly Sharpe at $10M; torque half-life x pull half-life, equal weights")
for a in A: print(a, {b: oneline(trade(target(A[a] - B[b]), "close")) for b in B}, flush=True)
print("weight of the pull", {w: oneline(trade(target(A[10] - w * B[10]), "close")) for w in (0, .5, 1, 2)}, flush=True)
print("band", {b: oneline(trade(target(A[10] - B[10]), "close", band=b)) for b in (0, .5, 1, 2)}, flush=True)
print("arm without volume: alone", oneline(trade(target(A1[10]), "close")), "| with pull", oneline(trade(target(A1[10] - B[10]), "close")), flush=True)
print("size power", {p: oneline(trade(target(A[10] - B[10], power=p), "close")) for p in (0, .5, 1.5, 2)}, flush=True)
W = target(A[10] - B[10]); print("capital", {c: oneline(trade(W, "close", capital=c, band=.5)) for c in (1e6, 1e7, 5e7, 2e8)}, flush=True)
Lg, Sh = np.maximum(W, 0), np.minimum(W, 0)
for lab, w in (("long side", Lg), ("short side", Sh)):
    o = trade(w, "close"); mk_ = pd.Series(np.nanmean(np.where(ok, R, np.nan), 1), D).reindex(o.index).fillna(0); be = np.cov(o.gross, mk_)[0, 1] / mk_.var(); print(lab, "against the equal-weight market: net Sharpe of the hedged side", s_(o.net - be * mk_))
