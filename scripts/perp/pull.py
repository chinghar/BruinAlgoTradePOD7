"""Fetch the Binance archive into yearly parquet files. Files are parsed in memory as plain CSV. Run with python -I."""
import http.client, io, re, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from urllib.parse import quote, urlencode
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/v2/raw/perp"
S3, CDN = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision", "https://data.binance.vision"
FUND, PERP, SPOT = "data/futures/um/monthly/fundingRate/", "data/futures/um/monthly/klines/", "data/spot/monthly/klines/"
ALIAS = {"LUNA2": "LUNA", "DODOX": "DODO", "RAYSOL": "RAY"}
T = local()


def get(url, params=None):
    host, path = re.match(r"https://([^/]+)(/.*)", url).groups()
    path += "?" + urlencode(params) if params else ""
    for i in range(5):
        try:
            c = T.__dict__.get(host) or http.client.HTTPSConnection(host, timeout=30)
            T.__dict__[host] = c
            c.request("GET", path)
            r = c.getresponse(); x = r.read()
            if r.status == 200:
                return x
        except (http.client.HTTPException, OSError):
            pass
        c.close(); T.__dict__.pop(host, None)
        time.sleep(1 + 2 * i)
    raise RuntimeError(url)


def listing(prefix, delim=""):
    out, mark = [], ""
    while True:
        x = get(S3, params=dict(prefix=prefix, delimiter=delim, marker=mark)).decode()
        out += re.findall(r"<Prefix>([^<]+/)</Prefix>", x)[1:] if delim else [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+\.zip)</Key>.*?<Size>(\d+)</Size>", x, re.S)]
        m = re.search(r"<NextMarker>([^<]+)<", x)
        if "<IsTruncated>true" not in x:
            return out
        mark = m[1] if m else re.findall(r"<Key>([^<]+)</Key>", x)[-1]


def spot_of(s):
    b = s[:-4]
    m = re.match(r"^(1000000|1000|1M)(?=[A-Z])", b)
    k = {"1000": 1e3, "1000000": 1e6, "1M": 1e6}[m[1]] if m else 1.0
    b = b[len(m[1]):] if m else b
    return ALIAS.get(b, b) + "USDT", k


def parse(kind, key):
    z = zipfile.ZipFile(io.BytesIO(get(f"{CDN}/{quote(key)}")))
    d = pd.read_csv(z.open(z.namelist()[0]), header=None, dtype=str)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].apply(pd.to_numeric)
    t = d[0].where(d[0] < 1e14, d[0] // 1000)  # spot files switched to microseconds in 2025
    if kind == "fund":
        o = pd.DataFrame({"t": t, "rate": d[2]})
    else:
        o = pd.DataFrame({"t": t, "close": d[4], "qv": d[7]})
    return o.assign(sym=key.split("/")[-1].split("USDT")[0] + "USDT")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    spot = {p.split("/")[-2] for p in listing(SPOT, "/")}
    perp = [p.split("/")[-2] for p in listing(FUND, "/")]
    pairs = {s: spot_of(s) for s in perp if s.endswith("USDT")}
    pairs = {s: v for s, v in pairs.items() if v[0] in spot}
    print("perpetuals", len(perp), "with a spot pair", len(pairs), flush=True)
    pd.DataFrame([(s, *v) for s, v in pairs.items()], columns=["perp", "spot", "k"]).to_parquet(RAW / "pairs.parquet")
    pre = [("fund", FUND + s + "/") for s in pairs] + [("perp", f"{PERP}{s}/8h/") for s in pairs] + [("spot", f"{SPOT}{v}/8h/") for v in sorted({v[0] for v in pairs.values()})]
    with ThreadPoolExecutor(32) as ex:
        L = [(k, *f) for (k, _), fs in zip(pre, ex.map(lambda p: listing(p[1]), pre)) for f in fs if f[0][-11:-4] >= "2020-01"]
        mb = sum(x[2] for x in L) / 1e6
        print("files", len(L), "MB %.0f" % mb, flush=True)
        assert mb <= 300, "larger than the user approved"
        for y in range(2020, 2027):
            for kind in ("fund", "perp", "spot"):
                f = RAW / f"{kind}_{y}.parquet"
                if f.exists():
                    continue
                keys = [k for a, k, _ in L if a == kind and k[-11:-7] == str(y)]
                pd.concat(list(ex.map(lambda k: parse(kind, k), keys)), ignore_index=True).to_parquet(f)
            print(y, "done", flush=True)


main()
