"""US engine without peer networks (the version that goes abroad): stores its forecasts as H = 0 and the sums that foreign markets start from."""
import pickle, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd, run
from netspec.edge import engine as g, engine2 as e
if __name__ == "__main__":
    P = g.load(2004, 2024); F, B, C = e.forecasts(P, e.vols(P), None, 2006, 2024, (10,))
    for k in F[10]:
        pd.DataFrame(F[10][k], P["days"], P["ids"].astype(str)).to_parquet(run.TMP / f"us_0_{k}.parquet"); print(k, "2020Q1", np.round(B[10, k, 8080] * 1e3, 1).tolist())
    pickle.dump({(k, j): v for (h, k, j), v in C.items()}, open(run.TMP / "us_sums.pkl", "wb"))
