"""European index options to 2012: (1) implied volatility by maturity; (2) for each index, day and expiry, totals of open interest and volume weighted by gamma, delta and distance of the strike. Usage: ox1.py Y0 Y1"""
import sys, time; sys.path.insert(0, "src")
import pandas as pd
from podseven.data import connect
a, b = int(sys.argv[1]), int(sys.argv[2]); assert b <= 2012; c = connect().connection.connection; O = "data/v2/raw/futures_eu/"; I = "(506496,504880,506497,506528,506522,506534,702263,724174,701057,506552)"; t = time.time(); iv, oi = [], []
for y in range(a, b + 1):
    iv.append(pd.read_sql(f"select securityid::int id, date, days::int, callput cp, impliedvol::float8 iv, forwardprice::float8 f, strike::float8 k, premium::float8 p from optionm_europe.std_option_price_{y} where securityid in {I} and impliedvol > 0", c, parse_dates=["date"]))
    oi.append(pd.read_sql(f"""select p.securityid::int id, p.date, o.expiration, max(p.underlyinglast)::float8 s, max(p.contractsize)::float8 size, count(*) n,
      sum(case when o.callput='C' then p.openinterest else 0 end)::float8 oi_c, sum(case when o.callput='P' then p.openinterest else 0 end)::float8 oi_p,
      sum(case when o.callput='C' then p.openinterest*p.gamma else 0 end)::float8 g_c, sum(case when o.callput='P' then p.openinterest*p.gamma else 0 end)::float8 g_p,
      sum(case when o.callput='C' then p.openinterest*p.gamma*(o.strike/p.underlyinglast-1) else 0 end)::float8 f_c, sum(case when o.callput='P' then p.openinterest*p.gamma*(o.strike/p.underlyinglast-1) else 0 end)::float8 f_p,
      sum(case when o.callput='C' then p.openinterest*p.delta else 0 end)::float8 d_c, sum(case when o.callput='P' then p.openinterest*p.delta else 0 end)::float8 d_p,
      sum(case when o.callput='C' then p.volume else 0 end)::float8 v_c, sum(case when o.callput='P' then p.volume else 0 end)::float8 v_p,
      sum(case when o.callput='C' then p.volume*p.delta else 0 end)::float8 vd_c, sum(case when o.callput='P' then p.volume*p.delta else 0 end)::float8 vd_p,
      sum(case when o.callput='C' then p.volume*p.vega else 0 end)::float8 vv_c, sum(case when o.callput='P' then p.volume*p.vega else 0 end)::float8 vv_p
      from optionm_europe.option_price_{y} p join optionm_europe.option o on o.optionid=p.optionid and o.securityid=p.securityid
      where p.securityid in {I} and p.gamma > 0 and p.underlyinglast > 0 and p.impliedvolatility > 0 group by 1,2,3""", c, parse_dates=["date", "expiration"])); print(y, len(iv[-1]), len(oi[-1]), f"{time.time() - t:.0f}s", flush=True)
pd.concat(iv).to_parquet(O + f"iv_{a}.parquet"); pd.concat(oi).to_parquet(O + f"oi_{a}.parquet")
