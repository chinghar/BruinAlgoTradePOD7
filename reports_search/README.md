# Search log, 2027-01-01: from idea 31 to idea 32

Goal: a physics-based strategy that is more novel than idea 31 (closing-auction kicks), passes the same bar, and is related to the original peer-oscillator idea. One idea came through: [heat and quakes](../reports_quake/RESULTS.md). Everything else was dropped. All screens below used data of 2012 and earlier, except where a year is named.

These are screening results, not registered tests. They come from notes taken during the search. Most printouts were not kept. The scripts are in `scripts/search32/`. They are scratch code, kept as a record; they read licensed data that is not in this repository.

## Real effects that could not be traded

| Idea | What was found | Why dropped |
|---|---|---|
| Two clocks: share clock against trade clock inside a day | Moves made while the clocks run apart last, moves in step come back (t 7 to 9) | Net Sharpe 0.57 in 2012. See [result](../reports_clocks/RESULTS.md) |
| Torque: average trade price against volume-weighted price, accumulated with friction | Later move of about one arm; net Sharpe about 1.5 to 1.8 as an upper bound that traded at the same close | Close to the APB measure of Chinese broker research, which does as well. One day later about 0.5 |
| Trade cloud book, two auctions a day | Net Sharpe 3.3 at a flat 3 bp | Turnover of 11 to 13 times a day; price impact removes the profit |
| Dark mass: large off-market prints | Forecast the next day (t 7.4) | The prints arrive after the close; nothing is left a day later |
| Collision law: overnight moves given back when few shares traded before the open | Share given back falls from 0.29 to about 0 as trading before the open grows | Needs the opening auction; negative in 2010-2012 without look-ahead |
| Legal echo in Japan: margin trades must close within six months | -97 bp in the last 10 days before the deadline (t -6.1), 1992-2012; nothing at six months in Korea or Taiwan | Strong to 2000, gone after 2001 |
| Mortgage coupon chain (TBA), 2011-2015 | Springs between coupons are real | Pull worth 0.1 tick, cost about 0.5 tick |
| Wholesalers' give-back tilt (Maxwell's demon) | To day 10: t 1.7 | Negative in 2012; books lose after costs |

## No usable effect

| Idea | Result |
|---|---|
| Lock-in amplifier on trading at the minute mark | Volume jumps 26% after the mark, but the push does not forecast returns (t -1.3) |
| Spin echo, echo delays | No ridge at equal delays (t 0.4) |
| Kapitza: overpriced stocks held up by shaking | t mostly below 1.7 |
| Employee vesting tide | Stock pay is only 0.1 to 0.2 days of volume a quarter |
| Heat-engine loop area, adiabatic piston, rocket law, removal of network modes | Nothing large enough to trade |
| Hidden-force rectifier, foreshocks, market charge from kicks, clamp release after option expiry, Korea T+3 forced sales | Nothing |
| Market-wide trade cloud, buyers' against sellers' centre, split below a minute | Nothing |
| Scan of 62 daily measures from trades and quotes | At best about 40 bp a month at slow speed |
| Force law of trader groups, coins 2020-2022 | Small or nothing |

## Lessons
- A round trip in stocks costs about 5% of one day's standard deviation. A daily signal needs a rank skill of 5 to 10% at the trades it makes. Signals from the shape of a day's trading did not reach that.
- Options offered more edge per trade, which is how idea 32 came up.
- Compare each price series with a second source before the first test. Two errors in European prices were found only after results had been seen.
- Count of trials used for idea 32: 1,500.
