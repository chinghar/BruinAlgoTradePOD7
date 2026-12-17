"""AUDIT 3 of run 1 (user-approved): the run's window started one month early (leg counts checked on the formation
date, returns labelled by realisation date), so it included a month formed with 2 long / 1 short names. Same frozen
strategy, the pre-stated window applied correctly: first realisation month whose book had >= 50 names per leg."""
import json
import pandas as pd
from netspec.edge import seal, panel, ibes, bt, strat_pead as C

with seal.audit_run(1, "rule-6 audit 3 (user-approved): correct the evaluation-window off-by-one"):
    w, R = C.book(panel.load("sealed"), ibes.load("statsum", 1973, 1996), ibes.load("actu", 1973, 1996))
    legs = pd.concat([(w > 0).sum(1), (w < 0).sum(1)], axis=1).min(axis=1)
    form = legs[(legs >= 50) & (legs.index >= "1973-01-31")].index.min()
    start = w.index[w.index.get_loc(form) + 1]
    res, o = C.performance(w, R, start, "1996-12-31")
    res["min_leg_held"] = int(legs.shift(1).reindex(o.index).min())
    res["pass_alpha"] = bool(res["alpha_ann"] > 0 and res["alpha_t"] >= 2.33)
    res["pass_coverage"] = bool(res["months"] >= 100)
    res["PASS"] = res["pass_alpha"] and res["pass_coverage"]  # recent-5 net > 0 recorded before the run
    out = {"formation_start": str(form.date()), "realisation_start": str(start.date()), **res}
(seal.ROOT / "reports_v2" / "confirm_1_corrected.json").write_text(json.dumps(out, indent=1, default=float))
bt.log({"id": "AUDIT1c", "family": "confirmation audit", "desc": "CONFIRM1 with the pre-stated window applied correctly (off-by-one fixed); strategy unchanged; user-approved", **out})
print(json.dumps(out, indent=1, default=float))
