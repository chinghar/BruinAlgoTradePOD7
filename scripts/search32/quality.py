import sys; sys.path[:0] = ["src"]; import numpy as np, pandas as pd; from netspec.edge import quake_eu as eu
for a, b in ((2004, 2012), (2010, 2023)):
    D, n, M = eu.moves(a, b); r = np.abs(M["rx"]); ok = eu.at_close(D, n, M); U = eu.underlying(); U = U[U.date.isin(D) & U.s.isin(n)]; print(a, b, "days", len(D), "names", len(n), "moves beyond 50%:", int((r > .5).sum()), "beyond 100%:", int((r > 1).sum()), "| quote stock-days kept by the close rule", round(sum(map(len, ok.values())) / len(U), 4))
    i, j = np.where(r > .5); print(pd.DataFrame({"date": D[i], "s": n[j], "rx": M["rx"][i, j], "r": M["r"][i, j]}).sort_values("date").round(3).tail(28).to_string() if b == 2023 else "")
