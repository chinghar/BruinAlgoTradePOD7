"""Loaders. Every one goes through the seal: Ken French rows in the slice are dropped, CRSP years refused."""
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from . import seal

KF_DIR = seal.ROOT / "data" / "v2" / "kf"
KF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"
CRSP_DIR = seal.ROOT / "data" / "v2" / "raw"


def _kf_raw(name):
    p = KF_DIR / f"{name}_CSV.zip"
    if not p.exists():
        KF_DIR.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(KF_URL.format(name), headers={"User-Agent": "research-client"})
        p.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    with zipfile.ZipFile(p) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def kf(name, table=0, weighting="value"):
    """Ken French file -> float frame in decimals, date index, sealed rows dropped.

    table: index of the data block (0 = first; for portfolio files the first block is value-weighted).
    Monthly files keep only the monthly block (annual blocks are skipped)."""
    lines = _kf_raw(name).splitlines()
    blocks, cur, header = [], None, None
    for ln in lines:
        cells = [c.strip() for c in ln.split(",")]
        if cells and cells[0].isdigit() and len(cells[0]) in (6, 8) and len(cells) > 1:
            if cur is None:
                cur = {"header": header, "rows": []}
                blocks.append(cur)
            cur["rows"].append(cells)
        else:
            cur = None
            if len(cells) > 1 and cells[0] == "" and any(cells[1:]):
                header = cells
    b = blocks[table]
    n = len(b["rows"][0])
    cols = b["header"][1:n] if b["header"] and len(b["header"]) >= n else [f"c{i}" for i in range(1, n)]
    df = pd.DataFrame([r[1:n] for r in b["rows"]], columns=cols).astype(float)
    d0 = b["rows"][0][0]
    fmt = "%Y%m%d" if len(d0) == 8 else "%Y%m"
    idx = pd.to_datetime([r[0] for r in b["rows"]], format=fmt)
    if fmt == "%Y%m":
        idx = idx + pd.offsets.MonthEnd(0)
    df.index = idx
    df = df.replace([-99.99, -999], np.nan) / 100.0
    return seal.drop(df)


def segments(df, min_rows=1):
    """Split a frame around the seal into (early, late) contiguous pieces."""
    idx = pd.DatetimeIndex(df.index)
    out = [df[idx < seal.LO], df[idx > seal.HI]]
    if seal.is_open():
        out = [df]
    return [s for s in out if len(s) >= min_rows]


def crsp_daily(y0, y1, cols=None):
    """CRSP daily stock file years y0..y1 (from the v2 pulls, 1970-2024). Refuses sealed years."""
    seal.check(f"{y0}-01-01", f"{y1}-12-31")
    return pd.concat([pd.read_parquet(CRSP_DIR / f"crsp_{y}.parquet", columns=cols) for y in range(y0, y1 + 1)],
                     ignore_index=True)
