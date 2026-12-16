"""DEV trials (E11, E18), VAL looks (E9), freeze record and the one-shot HOLDOUT runner (E1, E20).

Logs are append-only JSON lines. Nothing here edits or deletes an earlier entry.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from podseven.costs import net, sharpe

from . import ROOT, data, guard, load_params, stats, strategy

LOG = ROOT / "reports_v2" / "trials.jsonl"
VAL_LOG = ROOT / "reports_v2" / "val_looks.jsonl"
FROZEN = ROOT / "reports_v2" / "frozen_v2.json"
OUT = ROOT / "data" / "v2" / "trials"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def read_log(path=LOG):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def append(entry, path=LOG):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


def method_of(tid, log):
    if tid is None:
        return load_params()["method"]
    plans = [e for e in log if e["type"] in ("plan", "ablation_plan") and e["id"] == tid]
    if not plans:
        raise KeyError(f"no trial {tid}")
    return plans[-1]["method"]


def prior_srs(log):
    """Weekly net Sharpes of every non-void looked-at configuration (trials and ablations)."""
    void = {e["id"] for e in log if e["type"] == "void"}
    return [e["weekly_sr_net"] for e in log if e["type"] in ("result", "ablation_result")
            and e["id"] not in void and e.get("weekly_sr_net") is not None]


def diagnose(res, w, p):
    """Numbers that answer: gross signal, turnover, a few networks, one sub-period, Fourier peaks?"""
    att = res["attrib"]
    att = att[(att.date >= w.date.min()) & (att.date <= w.date.max())] if len(att) else att
    by_net = att.groupby("net").pnl.sum().sort_values(ascending=False) if len(att) else pd.Series(dtype=float)
    tot = by_net.sum()
    yr = w.assign(y=pd.to_datetime(w.date).dt.year).groupby("y")
    return {"gross_sr_by_year": {int(k): round(sharpe(g.gross, 52), 2) for k, g in yr if len(g) > 10},
            "net10_ret_by_year": {int(k): round(float(net(g, 10).sum()), 4) for k, g in yr},
            "pnl_top5_networks_share": float(by_net.head(5).sum() / tot) if tot else None,
            "n_networks_traded": int(len(by_net)),
            "share_networks_positive": float((by_net > 0).mean()) if len(by_net) else None}


def run_dev(method, p=None, n_null=0, nulls_if_pass=True, trial_srs=()):
    p = p or load_params()
    p["method"] = method
    s = p["splits"]["dev"]
    qs, daily = data.load_quarters(p, "dev"), data.load_daily_ret(p, "dev")
    ff = data.factors(p, s["warmup_start"], s["eval_end"])
    res = strategy.run(qs, daily, p, s["eval_start"], s["eval_end"])
    per = stats.window(res["periods"], s["eval_start"], s["eval_end"])
    g = stats.dev_gate(per, ff, p, trial_srs)
    if nulls_if_pass and g["pass_sharpe"] and g["pass_dsr"] and g["pass_alpha"]:
        pers, fb = strategy.null_draws(qs, res["nets"], daily, p, s["eval_start"], s["eval_end"],
                                       p["gates"]["dev"]["n_null"], p["random_networks"]["seed"])
        ns = stats.null_sharpe(pers, p, s["eval_start"], s["eval_end"])
        g = stats.dev_gate(per, ff, p, trial_srs, ns)
        g["null_fallbacks"] = fb
    return res, per, g


def trial(tid, parent, change, reason, expected, kind="trial"):
    log = read_log()
    if any(e["id"] == tid for e in log):
        raise ValueError(f"trial id {tid} already used")
    p = load_params()
    n_trials = len({e["id"] for e in log if e["type"] == "plan"})
    if kind == "trial" and n_trials >= p["budget"]["max_trials"]:
        raise RuntimeError("trial budget exhausted")
    method = {**method_of(parent, log), **change}
    unknown = set(change) - set(p["method"])
    if unknown:
        raise KeyError(f"unknown method keys {unknown}")
    plan = "plan" if kind == "trial" else "ablation_plan"
    append({"type": plan, "id": tid, "parent": parent, "change": change, "reason": reason,
            "expected": expected, "method": method, "git_head": _head(), "utc": _now()})
    res, per, g = run_dev(method, p, trial_srs=prior_srs(log), nulls_if_pass=(kind == "trial"))
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_parquet(OUT / f"{tid}_periods.parquet")
    res["attrib"].to_parquet(OUT / f"{tid}_attrib.parquet")
    res["descs"].to_parquet(OUT / f"{tid}_networks.parquet")
    sh = [g[f"sharpe_{b}bps"] for b in p["costs"]["bps"]]
    audit = bool(max(sh) > p["budget"]["sharpe_audit"])  # a large positive Sharpe suggests lookahead
    entry = {"type": "result" if kind == "trial" else "ablation_result", "id": tid, "utc": _now(),
             "status": "audit_required" if audit else ("pass" if g["pass"] else "fail"),
             **{k: v for k, v in g.items()}, "diag": res["diag"], "diagnostics": diagnose(res, per, p)}
    append(entry)
    n_used = len({e["id"] for e in read_log() if e["type"] == "plan"})
    print(f"✅ {kind} {tid}: {json.dumps(change)} - net SR {g['sharpe_10bps']:.2f} (gross {g['sharpe_0bps']:.2f}, "
          f"turnover {g['turnover']:.2f}, alpha t {g['alpha_t']:.2f}, DSR {g['dsr']:.2f}, "
          f"sub {[round(x, 2) for x in g['sub_sharpe']]}, peaks {res['diag']['peak_share']:.3f}) "
          f"{entry['status'].upper()} - {n_used}/{p['budget']['max_trials']}")
    return entry


def void(tid, bug):
    append({"type": "void", "id": tid, "bug": bug, "utc": _now()})


def diagnosis(tid, text):
    append({"type": "diagnosis", "id": tid, "text": text, "utc": _now()})


def null_diagnostic(tid, n=None):
    """E10 random networks for a trial that did not reach gate 4: a report diagnostic, never a gate verdict."""
    p = load_params()
    p["method"] = method_of(tid, read_log())
    s = p["splits"]["dev"]
    n = n or p["gates"]["dev"]["n_null"]
    qs, daily = data.load_quarters(p, "dev"), data.load_daily_ret(p, "dev")
    res = strategy.run(qs, daily, p, s["eval_start"], s["eval_end"])
    real = sharpe(net(stats.window(res["periods"], s["eval_start"], s["eval_end"]), p["costs"]["main_bps"]),
                  p["costs"]["periods_per_year"])
    pers, fb = strategy.null_draws(qs, res["nets"], daily, p, s["eval_start"], s["eval_end"], n,
                                   p["random_networks"]["seed"])
    ns = stats.null_sharpe(pers, p, s["eval_start"], s["eval_end"])
    gross = np.array([sharpe(stats.window(x, s["eval_start"], s["eval_end"]).gross, 52) for x in pers])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"net_sharpe": ns, "gross_sharpe": gross}).to_parquet(OUT / f"{tid}_nulls.parquet")
    e = {"type": "null_diagnostic", "id": tid, "utc": _now(), "n": n, "real_net_sharpe": real,
         "null_median": float(np.median(ns)), "null_p95": float(np.percentile(ns, 95)),
         "share_null_above_real": float((ns >= real).mean()), "null_gross_median": float(np.median(gross)),
         "fallbacks": fb, "note": "diagnostic only: the trial failed DSR, so gate 4 was not reached (E3a)"}
    append(e)
    print(f"✅ random networks for {tid}: real {real:.2f} vs null p95 {e['null_p95']:.2f} "
          f"(median {e['null_median']:.2f}, {e['share_null_above_real']:.1%} of draws >= real)")
    return e


# ---------------------------------------------------------------- freeze, VAL, HOLDOUT

def _hashes():
    files = [ROOT / "config" / "params_v2.yaml", ROOT / "DECISIONS_V2.md", *sorted((ROOT / "src" / "netspec").glob("*.py"))]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def freeze(tid, out=FROZEN):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; a freeze record is never overwritten")
    dirty = subprocess.run(["git", "status", "--porcelain", "src/netspec", "config/params_v2.yaml", "DECISIONS_V2.md"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"uncommitted changes:\n{dirty}")
    rec = {"trial": tid, "method": method_of(tid, read_log()), "hashes": _hashes(), "git_head": _head(), "utc": _now()}
    out.write_text(json.dumps(rec, indent=1))
    return rec


def verify(rec):
    now = _hashes()
    bad = [k for k, v in rec["hashes"].items() if now.get(k) != v]
    if bad:
        raise RuntimeError(f"frozen files changed since the freeze: {bad}")


def run_split(p, split, method, n_null):
    """Pull is done by the caller. Builds caches, runs, null draws, VAL-style gate on the split's eval window."""
    s = p["splits"][split]
    p["method"] = method
    data.build_split(p, split)
    qs, daily = data.load_quarters(p, split), data.load_daily_ret(p, split)
    ff = data.factors(p, s["warmup_start"], s["eval_end"])
    res = strategy.run(qs, daily, p, s["eval_start"], s["eval_end"])
    per = stats.window(res["periods"], s["eval_start"], s["eval_end"])
    pers, fb = strategy.null_draws(qs, res["nets"], daily, p, s["eval_start"], s["eval_end"], n_null, p["random_networks"]["seed"])
    ns = stats.null_sharpe(pers, p, s["eval_start"], s["eval_end"])
    p2 = {**p, "splits": {**p["splits"], "val": {**p["splits"]["val"], "eval_start": s["eval_start"],
                                                  "eval_end": s["eval_end"]}}}
    g = stats.val_gate(per, ff, p2, ns)
    g.update({"null_fallbacks": fb, "null_median": float(np.median(ns)), "diag": res["diag"]})
    return g, per


def gate_md(title, g, note):
    rows = [("Net Sharpe (10 bps) ≥ 0.5", f"{g['sharpe_10bps']:.3f}", g["pass_sharpe"]),
            (f"Net alpha > 0, NW t ≥ {g.get('t_bar', '')}".strip(), f"{g['alpha']:.5f} (t {g['alpha_t']:.2f})", g["pass_alpha"]),
            ("Net Sharpe > 95th pct of random networks", f"{g['sharpe_10bps']:.3f} vs {g['null_pct_value']:.3f}", g["pass_null"])]
    t = "\n".join(f"| {a} | {b} | {'PASS' if c else 'FAIL'} |" for a, b, c in rows)
    return (f"# {title}\n\n**Verdict: {'PASS' if g['pass'] else 'FAIL'}**\n\n{note}\n\n| Criterion | Value | Result |\n"
            f"|---|---|---|\n{t}\n\nGross Sharpe {g['sharpe_0bps']:.3f}; 20 bps Sharpe {g['sharpe_20bps']:.3f}; "
            f"turnover {g['turnover']:.3f}/week; Fourier peak share {g['diag']['peak_share']:.3f}.\n")


def val_look(look, tid):
    log, vlog = read_log(), read_log(VAL_LOG)
    p = load_params()
    res = [e for e in log if e["type"] == "result" and e["id"] == tid]
    if not res or res[-1]["status"] != "pass":
        raise RuntimeError(f"trial {tid} has not passed the DEV gate")
    if len({e["look"] for e in vlog if e["type"] == "plan"}) >= p["splits"]["val"]["max_looks"]:
        raise RuntimeError("no VAL looks left")
    dirty = subprocess.run(["git", "status", "--porcelain", "src/netspec", "config"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise RuntimeError("commit the candidate before a VAL look")
    head = _head()
    append({"type": "plan", "look": look, "trial": tid, "commit": head, "utc": _now()}, VAL_LOG)
    with guard.open_val(look, {"trial": tid, "commit": head}, p=p):
        db = data.connect()
        data.pull(db, p, "val")
        db.close()
        g, per = run_split(p, "val", method_of(tid, log), p["gates"]["val"]["n_null"])
    g["t_bar"] = p["gates"]["val"]["alpha_t_min"]
    append({"type": "result", "look": look, "trial": tid, "commit": head, "utc": _now(), **g}, VAL_LOG)
    note = ("VAL (2015-2024) is not pristine: v1's sealed test used the same years. "
            f"Look {look} of {p['splits']['val']['max_looks']}, trial {tid}, commit {head}.")
    (ROOT / "reports_v2" / f"val_look_{look}.md").write_text(gate_md(f"VAL look {look}", g, note))
    print(f"✅ VAL look {look} ({tid}) - net SR {g['sharpe_10bps']:.2f}, alpha t {g['alpha_t']:.2f} "
          f"{'PASS' if g['pass'] else 'FAIL'}")
    return g


def holdout(frozen=FROZEN, lock_dir=None, p=None, n_null=None, out_md=None, pull=True):
    """E20: the authors' one-shot HOLDOUT run (1973-1996). Verifies the freeze, takes the one-time lock,
    pulls 1970-1996 CRSP, runs the frozen configuration and applies the VAL gate's criteria."""
    rec = json.loads(Path(frozen).read_text())
    p = p or load_params()
    verify(rec)
    with guard.open_holdout({"frozen": str(frozen), "trial": rec["trial"]}, lock_dir=lock_dir, p=p):
        if pull:
            db = data.connect()
            data.pull(db, p, "holdout")
            db.close()
        g, per = run_split(p, "holdout", rec["method"], n_null or p["gates"]["val"]["n_null"])
    g["t_bar"] = p["gates"]["val"]["alpha_t_min"]
    note = (f"HOLDOUT 1973-1996, run once. Frozen trial {rec['trial']} at commit {rec['git_head']}. "
            "Criteria: the VAL gate's (net Sharpe ≥ 0.5, alpha t ≥ 2.13, above the 95th random-network pct).")
    md = gate_md("HOLDOUT result", g, note)
    Path(out_md or ROOT / "reports_v2" / "holdout_result.md").write_text(md)
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(description="v2 runner")
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("trial")
    t.add_argument("--id", required=True)
    t.add_argument("--parent")
    t.add_argument("--change", default="{}")
    t.add_argument("--reason", required=True)
    t.add_argument("--expected", required=True)
    t.add_argument("--ablation", action="store_true")
    v = sp.add_parser("void")
    v.add_argument("--id", required=True)
    v.add_argument("--bug", required=True)
    d = sp.add_parser("diagnosis")
    d.add_argument("--id", required=True)
    d.add_argument("--text", required=True)
    f = sp.add_parser("freeze")
    f.add_argument("--id", required=True)
    vl = sp.add_parser("val")
    vl.add_argument("--look", type=int, required=True)
    vl.add_argument("--id", required=True)
    nd = sp.add_parser("nulls")
    nd.add_argument("--id", required=True)
    nd.add_argument("--n", type=int)
    sp.add_parser("holdout")
    a = ap.parse_args(argv)
    if a.cmd == "trial":
        trial(a.id, a.parent, json.loads(a.change), a.reason, a.expected, "ablation" if a.ablation else "trial")
    elif a.cmd == "void":
        void(a.id, a.bug)
    elif a.cmd == "diagnosis":
        diagnosis(a.id, a.text)
    elif a.cmd == "freeze":
        print(freeze(a.id))
    elif a.cmd == "nulls":
        null_diagnostic(a.id, a.n)
    elif a.cmd == "val":
        val_look(a.look, a.id)
    else:
        print(holdout())


if __name__ == "__main__":
    main()
