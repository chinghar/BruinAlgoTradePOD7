"""Is accumulated torque a known factor in disguise? Neutral to style exposures, regressions on factors, controls in the cross-section. 2005-2012."""
import io, contextlib
from tbase import *
with contextlib.redirect_stdout(io.StringIO()): import ang
from ang import book2, decay, dip, lh, mix, r
E_ = g.exposures(P); E_ = np.asarray(E_, float) if not isinstance(E_, tuple) else np.asarray(E_[0], float); print("exposures", E_.shape)
L_ = decay(dip * r, 10); a = book2(L_, band=.25); rep("dipole torque, half-life 10, band .25", a); b = book2(L_, band=.25, neut=np.nan_to_num(E_)); rep("  same, neutral to style exposures", b); c_ = book2(decay(mix * r, 10), band=.25, neut=np.nan_to_num(E_)); rep("  both arms, neutral to style exposures", c_)
a.to_csv(O / "ang_a.csv"); b.to_csv(O / "ang_b.csv")
# controls: today's and past returns, flow, relative volume, each accumulated the same way
day_ = np.nan_to_num(np.clip((n + dd) / sd, -5, 5)); flow = np.asarray(X[:, :, nm.index("flow")], float); ret = np.asarray(X[:, :, nm.index("charge retail")], float); big_ = np.asarray(X[:, :, nm.index("charge 50k")], float); last = np.asarray(X[:, :, nm.index("last place")], float); rng = np.asarray(X[:, :, nm.index("range place")], float)
ctl = {"return": day_, "return x volume": day_ * r, "volume": np.log(np.maximum(r, .05)), "order flow x volume": flow * r, "retail flow x volume": ret * r, "big flow x volume": big_ * r, "last place x volume": last * r, "range place x volume": rng * r}
B = np.stack([decay(v * ok, 10) for v in ctl.values()], -1); B = np.where(ok[:, :, None], B, np.nan); B = B - np.nanmean(B, 1, keepdims=True); B = np.nan_to_num(B / np.nanstd(B, 1, keepdims=True))
print("correlation of accumulated torque with each control", {k: round(float(np.corrcoef(L_[ok], B[:, :, q][ok])[0, 1]), 2) for q, k in enumerate(ctl)})
res = L_.copy()
for t in range(T):
    j = np.flatnonzero(ok[t]); 
    if len(j) > 100: F = np.c_[np.ones(len(j)), B[t, j]]; res[t, j] -= F @ np.linalg.lstsq(F, L_[t, j], rcond=None)[0]
rep("  torque after removing all eight controls", book2(res, band=.25)); rep("  controls: accumulated return x volume alone", book2(-B[:, :, 1], band=.25)); rep("  controls: last place x volume alone", book2(-B[:, :, 6], band=.25)); rep("  controls: order flow x volume alone", book2(B[:, :, 3], band=.25))
