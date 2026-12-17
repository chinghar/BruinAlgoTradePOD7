"""ONE-SHOT confirmation run 1 for candidate C1 (PEAD/SUE) on the sealed slice 1973-1996. Never rerun.
Evaluation window: from the first month-end >= 1973-01-31 at which both legs hold >= 50 stocks, to 1996-12-31.
Pass: alpha > 0 with NW t >= 2.33 on FF5+Mom+ST_Rev; >= 100 months (independent monthly bets) and >= 60 months;
recent-5-year (2020-2024) net return > 0 (from c1_reproduce.py, recorded in confirm_1.md)."""
import json, traceback
from datetime import datetime, timezone
import pandas as pd
from netspec.edge import seal, panel, ibes, bt, strat_pead as C

RECENT5_CUM_NET = 0.5397  # from c1_reproduce.py, recorded before the run
out = {"run": 1, "candidate": "C1 PEAD/SUE", "utc": datetime.now(timezone.utc).isoformat()}
with seal.confirm_run(1):
    try:
        st, ac = ibes.pull(1973, 1996)
        p = panel.build("sealed", range(1973, 1997))
        w, R = C.book(p, st, ac)
        legs = pd.concat([(w > 0).sum(1), (w < 0).sum(1)], axis=1).min(axis=1)
        ok = legs[(legs >= 50) & (legs.index >= "1973-01-31")]
        start = ok.index.min()
        res, o = C.performance(w, R, start, "1996-12-31")
        res["window_rule_start"] = str(start.date())
        res["pass_alpha"] = bool(res["alpha_ann"] > 0 and res["alpha_t"] >= 2.33)
        res["pass_coverage"] = bool(res["months"] >= 100)
        res["pass_recent5"] = RECENT5_CUM_NET > 0
        res["PASS"] = res["pass_alpha"] and res["pass_coverage"] and res["pass_recent5"]
        sub = {}
        for a_, b_ in [("1973", "1984-12-31"), ("1985", "1990-12-31"), ("1991", "1996-12-31")]:
            x = o["net"][(o.index >= a_) & (o.index <= b_)]
            sub[f"{a_}-{b_[:4]}"] = {"months": len(x), "sr_net": bt.sharpe(x, 12) if len(x) > 12 else None}
        res["subperiods"] = sub
        out["result"] = res
    except Exception:
        out["error"] = traceback.format_exc()
(seal.ROOT / "reports_v2" / "confirm_1_result.json").write_text(json.dumps(out, indent=1, default=float))
bt.log({"id": "CONFIRM1", "family": "confirmation", "desc": "C1 PEAD/SUE one-shot sealed run", **out})
print(json.dumps(out, indent=1, default=float))
