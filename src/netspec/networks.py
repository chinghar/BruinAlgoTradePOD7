"""E6 network growth from residual Pearson correlations."""
import numpy as np

from .density import corr


def links(E, r_min):
    """Full-window C and the link matrix: corr >= r_min in BOTH halves of the window."""
    h = E.shape[0] // 2
    C, C1, C2 = corr(E), corr(E[:h]), corr(E[h:])
    L = (C1 >= r_min) & (C2 >= r_min)
    np.fill_diagonal(L, False)
    return C, L


def grow(E, m):
    """Disjoint networks (lists of column indices of E), grown from the strongest linked pairs."""
    C, L = links(E, m["link_min_corr"])
    i, j = np.nonzero(np.triu(L, 1))
    order = np.argsort(-C[i, j], kind="stable")
    taken = np.zeros(len(C), bool)
    nets = []
    for a, b in zip(i[order], j[order]):
        if len(nets) >= m["max_networks"]:
            break
        if taken[a] or taken[b]:
            continue
        mem = [a, b]
        while len(mem) < m["net_max"]:
            ok = ~taken & (L[mem].all(0) if m["link_rule"] == "clique" else L[mem].any(0))
            ok[mem] = False
            if not ok.any():
                break
            cand = np.flatnonzero(ok)
            mem.append(cand[np.argmax(C[np.ix_(mem, cand)].mean(0))])
        if len(mem) >= m["net_min"]:
            nets.append(np.array(sorted(mem)))
            taken[mem] = True
    return nets
