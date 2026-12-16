"""v2: small Pearson-correlation networks, density matrix, Fourier (DECISIONS_V2.md)."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path=None, overrides=None):
    """Locked config; `overrides` replace keys under `method` only (trial changes, E11)."""
    with open(path or ROOT / "config" / "params_v2.yaml") as f:
        p = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        if k not in p["method"]:
            raise KeyError(f"unknown method key {k!r}: only method parameters may change in a trial")
        p["method"][k] = v
    return p


def with_method(p, **kw):
    q = copy.deepcopy(p)
    q["method"].update(kw)
    return q
