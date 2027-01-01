"""State = damped sum of earlier days with everything known (closing print included) plus today's arm without auction prints. Daily files, 2005-2012, upper bound for the 15:40 version."""
import sys
from dpan import *
V = arms(); Q = {k: z(np.clip(V[k] / sd, -1.5, 1.5), U=ok) for k in V}; raw = {k: np.clip(np.nan_to_num(np.where(ok, V[k], 0) / sd), -1.5, 1.5) for k in V}; raw = {k: (v - (v * ok).sum(1, keepdims=True) / np.maximum(ok.sum(1, keepdims=True), 1)) * ok for k, v in raw.items()}; s0 = raw["D3"][ok].std(); print("std of arms in daily sd", {k: round(float(v[ok].std()), 4) for k, v in raw.items()})
def mix(old, new, hl): a = .5 ** (1 / hl); L = decay(old, hl); return np.vstack([np.zeros((1, N)), a * L[:-1]]) + new
for hl in (10, 20):
    for o_, n_ in (("D3", "D3"), ("D1", "D3"), ("D0", "D3"), ("D1", None), ("D0", None)):
        for nm_, M in (("z", Q), ("absolute", {k: v / s0 for k, v in raw.items()})): L = mix(M[o_], M[n_] if n_ else np.zeros((T, N)), hl); print(f"hl {hl} earlier {o_}, today {n_}, {nm_:8s}", line(trade(target(np.clip(L, -12, 12)), "close")), flush=True)
