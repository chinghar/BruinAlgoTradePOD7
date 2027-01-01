import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); from pool5 import *
Z = load2(("far_design_b40", "eu_far_b40", "others_far_b40")); f, tx, W = teach3(Z, range(2003, 2013), own=0.); ok = f.notna(); yr = Z.fri.dt.year; yc = q.centred(Z.y.clip(-1, 2), Z["T"]); fc = q.centred(f, Z["T"])
print("true slope of return on forecast (1 = forecast is right)"); print(pd.DataFrame({g: {lab: round((fc[k] * yc[k]).sum() / (fc[k] ** 2).sum(), 2) for lab, k in ((f"{a}-{b}", ok & (Z.g == i) & yr.between(a, b)) for a, b in ((2003, 2005), (2006, 2007), (2008, 2009), (2010, 2012)))} for i, g in enumerate(("US common", "Europe", "others"))}).to_string())
for s in (1., 2.):
    for ca in (.6, .7, .8):
        k = (Z.g > 0) & (yr >= 2006) & ok; o = {c: book3(Z[k], f[k], tx[k], h, bp, s=s, caution=ca) for c, h, bp in (("main", .5, 5), ("full", 1, 5), ("doubled", 1, 10))}; print(f"fresh slope {s} caution {ca}", {c: (round(bt.sharpe(x.net, 12), 2), round(bt.sharpe(x.net[x.index.year >= 2010], 12), 2), round(x.net.mean() * 1200, 1)) for c, x in o.items()}, "used", round(o["main"].used.mean(), 2), {y: round(v * 100, 1) for y, v in o["doubled"].net.groupby(o["doubled"].index.year).sum().items()}, flush=True)
k = (Z.g > 0) & (yr >= 2006) & ok
for lab, kk in (("Europe", k & (Z.g == 1)), ("others", k & (Z.g == 2))): show3(f"{lab} alone slope 2 caution .7", Z[kk], f[kk], tx[kk], s=2., caution=.7)
