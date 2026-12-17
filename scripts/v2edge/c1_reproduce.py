"""Reproduce frozen candidate C1 on the exploration period (1998-2024) and its most recent 5 years (2020-2024)."""
import json
from netspec.edge import panel, ibes, strat_pead as C

w, R = C.book(panel.load("late"), ibes.load("statsum", 1997, 2024), ibes.load("actu", 1997, 2024))
full, o = C.performance(w, R, "1998-01-01", "2024-12-31")
rec, o5 = C.performance(w, R, "2020-01-01", "2024-12-31")
print(json.dumps({"full": full, "recent5": rec | {"cum_net": float(o5["net"].sum())}}, indent=1, default=float))
