"""Shape by decile, large-stock version, restoring force toward the centre of mass. 2005-2012."""
import io, contextlib, openbk
with contextlib.redirect_stdout(io.StringIO()): from openbk import *; import path as PT
tq, z2, std = PT.tq, PT.z2, PT.std; L1 = decay(tq, 10)
# deciles of accumulated torque and of today's torque
for lab, s_ in (("today's torque", tq), ("accumulated torque", L1)):
    Rk = pd.DataFrame(np.where(ok, s_, np.nan)).rank(axis=1, pct=True).to_numpy(); c = np.cumsum(np.nan_to_num(np.clip(n + dd - np.nanmean(np.where(ok, n + dd, np.nan), 1, keepdims=True), -.3, .3)), 0); o = {}
    for h in (1, 10, 20): f = np.full((T, N), np.nan); f[:T - h] = c[h:] - c[:T - h]; f = np.where(ok & (yr >= 2005)[:, None], f, np.nan); o[f"{h} days"] = [round(float(np.nanmean(f[(Rk > q / 10) & (Rk <= (q + 1) / 10)]) * 1e4), 1) for q in range(10)]
    print(lab, "- mean excess return by decile, bp"); print(pd.DataFrame(o, index=range(1, 11)).T.to_string())
cap_ = P["cap"].to_numpy(); rk = pd.DataFrame(np.where(ok, cap_, np.nan)).rank(axis=1, ascending=False).to_numpy(); ok0 = ok.copy(); import types
def sub(n_):  # restrict the universe used by target and trade
    openbk.ok = ok0 & (rk <= n_); 
for n_ in (300, 500, 800, 5000):
    sub(n_); m = openbk.ok
    for c_ in (1e7, 5e7): rep(f"largest {n_}, half-life 10, ${c_ / 1e6:.0f}M", trade(target(L1 * m, cap=.03), "close", capital=c_))
    rep(f"largest {n_}, half-life 5, $10M", trade(target(decay(tq, 5) * m, cap=.03), "close"))
    rep(f"largest {n_}, one day later", trade(target(L1 * m, cap=.03), "close", lag=1))
    a, b = std(decay(tq, 10)), std(decay(z2, 10)); rep(f"largest {n_}, torque minus pull to mass", trade(target((a - b) * m, cap=.03), "close")); rep(f"largest {n_}, pull to mass alone", trade(target(-b * m, cap=.03), "close")); rep(f"largest {n_}, torque minus pull, one day later", trade(target((a - b) * m, cap=.03), "close", lag=1))
