import json, sys
for p in sys.argv[1:]:
    r = json.load(open(p)); print("==", p); print(r["diag"])
    for k, v in r["results"].items():
        a, b = v["lag1"], v["lag2"]
        if not a.get("n"): print(k, "empty"); continue
        print(f"{k:22s} g {a['sr_g']:6.2f} net {a['sr']:6.2f} ann {a['ann']:7.3f} at {a['alpha_t']:6.2f} to {a['to']:.2f} r5 {a['ret5']:6.3f} act {a['active']:.2f} | lag2 g {b['sr_g']:6.2f} net {b['sr']:6.2f}")
