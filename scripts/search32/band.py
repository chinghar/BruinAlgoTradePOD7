"""Far-month panels with a wider hedge band. Usage: band.py us|others|eu band"""
import sys, pathlib; sys.path.insert(0, "src"); sys.path.insert(0, str(pathlib.Path(__file__).parent)); import pandas as pd, warnings; warnings.filterwarnings("ignore"); from netspec.edge import quake as q; import oth, eu
K, w, b = pathlib.Path("data/v2/raw/quake_panels"), sys.argv[1], float(sys.argv[2]); q.BAND = b; far = pathlib.Path("data/v2/raw/quake_far"); n = f"_b{int(b * 100)}"
if w == "us": q.OPT = far; Z = q.panel(1997, 2012, "1998-07-01", "2012-12-21"); Z[Z.fri <= "2012-12-21"].to_parquet(K / f"far_design{n}.parquet", index=False)
if w == "others": q.moves = oth.moves_others; q.OPT = far; Z = q.panel(2004, 2012, "2005-06-01", "2012-12-21"); Z[Z.fri <= "2012-12-21"].to_parquet(K / f"others_far{n}.parquet", index=False)
if w == "eu": old = (K / "eu_far_2004_2012.parquet").read_bytes(); Z = eu.panel(2004, 2012, True, "2012-12-21"); Z.to_parquet(K / f"eu_far{n}.parquet", index=False); (K / "eu_far_2004_2012.parquet").write_bytes(old)
print(w, b, "traded", Z.traded.median().round(1), "sd", Z.y.clip(-1, 5).std().round(3))
