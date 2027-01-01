"""Sealed slice: 1973-01-01..1996-12-31 for US equities and Ken French data.

Loaders call `check` (raise) or `drop` (remove sealed rows). The seal opens only inside
`confirm_run(n)`, which needs reports_v2/confirm_n.md committed and unmodified, its code hash
matching the files it lists, and a fresh one-time lock data/v2/confirm_n.lock (exclusive create,
never deleted). At most 5 confirmation runs exist.
"""
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LO, HI = pd.Timestamp("1973-01-01"), pd.Timestamp("1996-12-31")
MAX_RUNS = 5
_STATE = {"open": None}


class SealError(RuntimeError):
    pass


def is_open():
    return _STATE["open"] is not None


def overlaps(start, end):
    return pd.Timestamp(start) <= HI and pd.Timestamp(end) >= LO


def check(start, end):
    if overlaps(start, end) and not is_open():
        raise SealError(f"{pd.Timestamp(start).date()}..{pd.Timestamp(end).date()} touches the sealed slice")


def drop(df):
    """Remove sealed rows from a date-indexed frame unless a confirmation run is open."""
    if is_open():
        return df
    idx = pd.DatetimeIndex(df.index)
    return df[(idx < LO) | (idx > HI)]


def code_hash(files):
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode())
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()


def _git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)


@contextmanager
def confirm_run(n):
    n = int(n)
    if not 1 <= n <= MAX_RUNS:
        raise SealError(f"confirmation run {n} outside 1..{MAX_RUNS}")
    doc = ROOT / "reports_v2" / f"confirm_{n}.md"
    rel = str(doc.relative_to(ROOT))
    if _git("ls-files", "--error-unmatch", rel).returncode != 0 or _git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        raise SealError(f"{rel} must be committed and unmodified")
    text = doc.read_text()
    files = re.findall(r"^- file: (\S+)$", text, flags=re.M)
    m = re.search(r"^code_hash: ([0-9a-f]{64})$", text, flags=re.M)
    if not files or not m or code_hash(files) != m.group(1):
        raise SealError("code hash in confirm file does not match the listed files")
    dirty = [f for f in files if _git("diff", "--quiet", "HEAD", "--", f).returncode != 0]
    if dirty:
        raise SealError(f"uncommitted changes in {dirty}")
    lock = ROOT / "data" / "v2" / f"confirm_{n}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # raises if this run was already used
    with os.fdopen(fd, "w") as f:
        json.dump({"n": n, "hash": m.group(1), "commit": _git("rev-parse", "HEAD").stdout.strip(),
                   "utc": datetime.now(timezone.utc).isoformat()}, f)
    _STATE["open"] = n
    try:
        yield lock
    finally:
        _STATE["open"] = None


@contextmanager
def audit_run(n, purpose):
    """Post-run diagnostics of an already-run, frozen candidate (rule 6 audits). Needs confirm_n.lock and
    reports_v2/confirm_n_result.json to exist; never usable before a run. Each opening is logged."""
    n = int(n)
    if not (ROOT / "data" / "v2" / f"confirm_{n}.lock").exists() or not (ROOT / "reports_v2" / f"confirm_{n}_result.json").exists():
        raise SealError(f"audit of run {n} needs its lock and result")
    with open(ROOT / "reports_v2" / "audit_log.jsonl", "a") as f:
        f.write(json.dumps({"run": n, "purpose": purpose, "utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    _STATE["open"] = f"audit{n}"
    try:
        yield
    finally:
        _STATE["open"] = None
