"""E3 statistics and the DEV / VAL gates (net of 10 bps one-way)."""
import numpy as np
import pandas as pd
from scipy import stats as st

from podseven.costs import alpha, net, period_factors, sharpe

EULER = 0.5772156649015329


def weekly_sr(r):
    r = pd.Series(r).dropna()
    return float(r.mean() / r.std(ddof=1))


def sr_var(r):
    """Sampling variance of the per-period Sharpe ratio (Mertens / Bailey-Lopez de Prado)."""
    r = pd.Series(r).dropna()
    sr, g3, g4 = weekly_sr(r), float(st.skew(r)), float(st.kurtosis(r, fisher=False))
    return (1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (len(r) - 1)


def dsr(r, trial_srs, min_trials):
    """Deflated Sharpe Ratio. trial_srs: weekly net Sharpes of all non-void trials so far, this one included."""
    r = pd.Series(r).dropna()
    T, sr = len(r), weekly_sr(r)
    g3, g4 = float(st.skew(r)), float(st.kurtosis(r, fisher=False))
    N = max(min_trials, len(trial_srs))
    v_cross = float(np.var(trial_srs, ddof=1)) if len(trial_srs) > 1 else 0.0
    V = max(v_cross, sr_var(r))
    sr0 = np.sqrt(V) * ((1 - EULER) * st.norm.ppf(1 - 1 / N) + EULER * st.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"dsr": float(st.norm.cdf(z)), "N": N, "sr0_weekly": float(sr0), "V": V, "V_cross": v_cross}


def window(per, a, b):
    return per[(per.date >= pd.Timestamp(a)) & (per.date <= pd.Timestamp(b))].reset_index(drop=True)


def perf(per, ff, p):
    """Sharpe at each cost, turnover, net alpha and t at the main cost."""
    c, ppy = p["costs"], p["costs"]["periods_per_year"]
    out = {"weeks": len(per), "turnover": float(per.turnover.mean()),
           "flat_weeks": int((per.n_pos == 0).sum()) if "n_pos" in per else None}
    for b in c["bps"]:
        out[f"sharpe_{b}bps"] = sharpe(net(per, b), ppy)
    rn = net(per, c["main_bps"])
    out["ann_ret_net"] = float(rn.mean() * ppy)
    out["ann_vol"] = float(rn.std(ddof=1) * np.sqrt(ppy))
    F = period_factors(per, ff, p["factors"])
    out["alpha"], out["alpha_t"] = alpha(rn, F)
    out["alpha_gross"], out["alpha_gross_t"] = alpha(per.gross, F)
    return out


def dev_gate(per, ff, p, trial_srs, null_sharpes=None):
    g, s = p["gates"]["dev"], p["splits"]["dev"]
    w = window(per, s["eval_start"], s["eval_end"])
    out = perf(w, ff, p)
    rn = net(w, p["costs"]["main_bps"])
    out["weekly_sr_net"] = weekly_sr(rn)
    out["sub_sharpe"] = [sharpe(net(window(w, a, b), p["costs"]["main_bps"]), p["costs"]["periods_per_year"])
                         for a, b in s["subperiods"]]
    out.update(dsr(rn, list(trial_srs) + [out["weekly_sr_net"]], g["dsr_min_trials"]))
    sh = out[f"sharpe_{p['costs']['main_bps']}bps"]
    out["pass_sharpe"] = bool(sh >= g["sharpe_min"] and all(x > g["subperiod_sharpe_min"] for x in out["sub_sharpe"]))
    out["pass_dsr"] = bool(out["dsr"] >= g["dsr_min"])
    out["pass_alpha"] = bool(out["alpha"] > 0 and out["alpha_t"] >= g["alpha_t_min"])
    out["pass_null"] = None
    if null_sharpes is not None:
        out["null_pct_value"] = float(np.percentile(null_sharpes, g["null_pct"]))
        out["null_median"] = float(np.median(null_sharpes))
        out["pass_null"] = bool(sh > out["null_pct_value"])
    out["pass"] = bool(out["pass_sharpe"] and out["pass_dsr"] and out["pass_alpha"] and out["pass_null"] is True)
    return out


def val_gate(per, ff, p, null_sharpes):
    g, s = p["gates"]["val"], p["splits"]["val"]
    w = window(per, s["eval_start"], s["eval_end"])
    out = perf(w, ff, p)
    sh = out[f"sharpe_{p['costs']['main_bps']}bps"]
    out["null_pct_value"] = float(np.percentile(null_sharpes, g["null_pct"]))
    out["pass_sharpe"] = bool(sh >= g["sharpe_min"])
    out["pass_alpha"] = bool(out["alpha"] > 0 and out["alpha_t"] >= g["alpha_t_min"])
    out["pass_null"] = bool(sh > out["null_pct_value"])
    out["pass"] = out["pass_sharpe"] and out["pass_alpha"] and out["pass_null"]
    return out


def null_sharpe(pers, p, a, b):
    return np.array([sharpe(net(window(x, a, b), p["costs"]["main_bps"]), p["costs"]["periods_per_year"])
                     for x in pers])
