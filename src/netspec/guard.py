"""E2 split guard: a date range is allowed only if BOTH ends lie inside the open split.

DEV is open by default. VAL and HOLDOUT open only inside their context managers, each of which
needs a fresh one-time lock file created with exclusive create and never deleted.
"""
import json
import os
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import ROOT, load_params

_STATE = {"split": "dev"}


def ranges(p=None):
    s = (p or load_params())["splits"]
    return {k: (pd.Timestamp(v["warmup_start"]), pd.Timestamp(v["eval_end"])) for k, v in s.items()}


def open_split():
    return _STATE["split"]


def check(start, end, p=None):
    """Refuse unless start <= end and both lie inside the open split's [warmup_start, eval_end]."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    lo, hi = ranges(p)[_STATE["split"]]
    if start > end or not (lo <= start <= hi) or not (lo <= end <= hi):
        raise ValueError(f"range {start.date()}..{end.date()} is outside the open split "
                         f"{_STATE['split']} ({lo.date()}..{hi.date()})")
    return start, end


def _lock(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # raises if the lock already exists
    with os.fdopen(fd, "w") as f:
        json.dump({**payload, "created_utc": datetime.now(timezone.utc).isoformat()}, f)
    return path


@contextmanager
def _open(split, lock_path, payload, v1_until):
    if _STATE["split"] != "dev":
        raise RuntimeError("another split is already open")
    lock = _lock(lock_path, payload)
    with ExitStack() as st:
        if v1_until is not None:  # v1 helpers keep their own seal (E2)
            from podseven import unsealed
            st.enter_context(unsealed(lock, v1_until))
        _STATE["split"] = split
        try:
            yield lock
        finally:
            _STATE["split"] = "dev"


def open_val(look, payload, lock_dir=None, p=None):
    p = p or load_params()
    if not 1 <= int(look) <= p["splits"]["val"]["max_looks"]:
        raise ValueError(f"VAL look {look} is outside 1..{p['splits']['val']['max_looks']}")
    d = Path(lock_dir) if lock_dir else ROOT / "data" / "v2"
    return _open("val", d / f"val_look_{int(look)}.lock", payload, p["splits"]["val"]["eval_end"])


def open_holdout(payload, lock_dir=None, p=None):
    p = p or load_params()
    d = Path(lock_dir) if lock_dir else ROOT / "data" / "v2"
    return _open("holdout", d / "holdout.lock", payload, None)
