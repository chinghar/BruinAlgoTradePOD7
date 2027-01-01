"""Later-year data for the unread sleeves of the no-exclusions portfolio, one connection at a time. Years are given on the command line; files already on disk are skipped."""
import sys
import pandas as pd
from netspec.edge import abroad, data, string, volosc, world

if __name__ == "__main__":
    what, y0, y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if what == "tsy":
        string.pull(y0, y1)
    if what == "opt":
        cal = volosc.calendar(pd.DatetimeIndex(sorted(data.crsp_daily(y0 - 1, y1, ["date"]).date.unique())))
        for y in range(y0, y1 + 1):
            if not (volosc.RAW / f"opt_{y}.parquet").exists():
                volosc._pull_year((y, cal[cal.entry.dt.year == y])); print("options", y, flush=True)
    if what == "world":
        for c in world.REGION:
            if not (world.RAW / f"{c}_{y0}_{y1}.parquet").exists():
                world._pull(([c], y0, y1))
        print("world done", flush=True)
    if what == "abroad":
        for c in abroad.DEV + abroad.EM:
            abroad._pull((c, y0, y1))
        print("abroad done", flush=True)
