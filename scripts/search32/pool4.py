import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); from pool3 import *
for lab, n in (("band .2", ("far_design", "eu_far_2004_2012", "others_far_design")), ("band .4", ("far_design_b40", "eu_far_b40", "others_far_b40"))):
    Z = load2(n); f, tx, _ = teach3(Z, range(2006, 2013), own=0.); ok = f.notna()
    for sc in (1., 1.33):
        for nm, k in {"fresh": Z.g > 0, "US common": Z.g == 0}.items(): k = k & ok; show(f"{lab} {nm} caution {.6 * sc:.1f}", Z[k], f[k], tx[k], sc)
