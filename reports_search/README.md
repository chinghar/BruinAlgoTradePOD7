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

# After idea 32 (also 2027-01-01)

| Idea | What was found | Outcome |
|---|---|---|
| Stress transfer: reports of peers that moved more than usual load the companies still to report | 0.6 to 0.8% of the straddle's price per standard deviation (t about 2); shocks at peers -0.6 to -0.8% (t -2 to -3) | Too small against option costs. Design years only |
| Quake law in corporate bonds, 2005-2012 | No cooling curve after shocks; only the known lag of bonds behind stocks | Dropped |
| Phase slip: will the report fall before expiry? | The date can be forecast (AUC 0.97) and surprise dates move straddles by 15 to 18%, but peers' slips add nothing and the gain roughly halves after 2006 | Dropped. Design years only |
| STOXX sector and country futures: gaps, one-way coupling | Gaps over five days fade a little (gross Sharpe 0.9), net of costs far less; one-way coupling gives nothing | Dropped. Design years only |
| Creep of dividend futures (idea 33) | Real on unseen years (t 3.7) | Failed its frozen test. See [result](../reports_creep/RESULTS.md) |

# European futures with a longer design window (2027-01-01, afternoon)

Goal: a new physics-based idea on European futures, with more design years than the four that misled us in idea 33. **Nothing reached the bar, so no frozen test was run.** Futures prices of 2013 and later were not read in this round. They stay free for a later test, except the Euro Stoxx 50 future, its dividend strip and the Bund future in 2013-2020, which idea 33 used. The split of the years was fixed before the screens. A written rules file was planned but not made, so these are screens, not registered tests.

Scripts in `scripts/search32/`: `lx1` to `lx9`, `ox1`, `ox2`, `vx1`, `vx2`, `pz1` to `pz4`, `dv1`, `se1`, `vp1`, `ctl1`, `hy1`, `am1`, `am2`, `cv1`. All but the two data pulls (`lx1`, `ox1`) were run again before this was committed, and the numbers below were checked against that run.

## The longer window
Official closes of eight national indices go back to 1988 or earlier, Brussels to the end of 1990 (Compustat Global). From 2007 on their daily returns match the futures settlements (correlation 0.97 or more in 40 of 48 market-years, the lowest about 0.88), so they can stand in for futures. Bond and rate futures start in 2007 at the earliest; no longer German bond history was found on WRDS. Volatility futures trade properly from 2010. Rebuilt from index options they go back to 2002 (daily correlation 0.85 to 0.91 with the nearest real contract in 2010-2012, up to 60 days out).

## What was screened (all data to 2012, Sharpe ratios a year)

| Idea | What was found | Outcome |
|---|---|---|
| Plain map: own past moves, turn of the month, bond month end | Market trend over 1 to 12 months 0.5 to 0.7 gross since 1988, but -0.2 to 0.4 in 2007-2012. Short rates and Schatz follow their own moves, about 1.0 gross at best; the slope between Schatz and Bobl does so at 1.3 to 1.6 gross, but -0.2 net. Bonds in the last three days of the month 0.85 gross | Known effects, below the bar |
| Learner on everything in daily closes and the calendar, eight indices, 1995-2012 | Market direction 0.6 to 0.9 net, 0.1 to 0.5 in the last three years; one index against the others below 0 net | Too low |
| The same on 47 sector and country futures, 2008-2012 | Gross 1.74 at the settlement, 0.10 one settlement later | Price noise |
| Spring pressed against its stop: close near the day's high or low | No rebound in Europe (-0.4) | Nothing |
| Yield curve as a stiff rod: short kinks relax faster | True in Short Sterling: in five days 12% of the longest wave is gone, 57% of the shortest but one | In the two large strips 0.1 to 0.6 bp a trade against a cost of 0.5 bp, on two years of data. Thin strips look better on paper (Swiss up to 1.1 net) |
| A shock at the short end of the German yield curve travels to the long end | One way, as a travelling pulse should: short slope to long slope 1.59 gross, the other way 0.23 | 0.62 net, below zero one settlement later |
| 15 option signals, among them open interest as a potential well and the depth of a volatility shock | All below 0.7 gross; learner -1.2 to +0.2 net | Nothing |
| Heat flow between eight volatility markets and the VIX | Adds nothing to the slope of the market's own curve (t 1.2) | Nothing. The known slope trade has 1.59 gross here, but its US twin fell from 1.74 to 0.32 net after 2012 |
| Each country's own phase in the month | -1.4 to -0.4 net | Nothing |
| Crystal growth: speed of the roll into the next contract | No link with later prices (501 rolls of share futures; bonds -0.01 on 24 quarters). After early rolls the last move of the calendar spread is smaller (correlation -0.68) | That move is under 2 bp on average |
| Tether of a dividend future to its final value | From the end of June to the end: -0.7% to +1.3% in 2009-2012, +4.1% in 2008 | One bet a year |
| Variance of one index against the others, hedged with futures | 1.05 gross, -1.49 net | Costs |
| Hysteresis memory, closing loops, arrow of time, neighbours' front, yield point, hot springs, fitted ringing | None beats the known one-year trend (0.63 net, 0.1 in 2007-2012) once entered one close later | Nothing |
| One-way coupling: an index that turns behind the market goes on following it | Nine liquid futures 2.25 gross, 0.85 net; by two-year period 1.8, 0.8, 0.2 net | Fades, and part of it looks like a difference in settlement minutes |

## How far these results reach
- The learner is not proof that no law exists. In a control, a planted law between indices with gross Sharpe 3.7 was found, one with 2.0 was not, and neither was a market-direction law with 1.0. Strong and fast laws are ruled out, weaker ones are not.
- OptionMetrics takes its cash index closes later than the futures settlements. Signals built on them look ahead: one showed a gross Sharpe of 1.57 that was not real.
- The sign of the one-way coupling was first coded the wrong way round and turned after the result was seen. Both tries count.
- Roughly 500 signal variants were looked at. Add them to the 1,570 counted so far.
- Not screened: single-stock futures (thin), swap futures (from 2009), and anything around bond auctions (the calendar needs outside data).

# After the futures round: seven more screens (2027-01-01, afternoon)

First a check of which WRDS libraries this login can really read. Then one cheap test for each market or data source not used before. **Nothing qualified, no frozen test was run.** Scripts: `cc1` to `cc4`, `cd1`, `tr1`, `tr2`, `wl0` to `wl2`, `fxp`, `mc1`, `mc2`, `es0`, `es1`, `inv`, `inv2`.

| Source and idea | Years | What was found | Outcome |
|---|---|---|---|
| Coins, 8-hour bars: learner on prices, volumes, spot gap and funding | 2020-2022 | 2.2 to 2.7 net when held three to seven days and entered 8 hours late; 1.2 to 1.9 in the halves of 2022. It lives on effects that are known: funding carry, breakouts at 90-day highs, size | No new law in it |
| Funding as a feedback controller with a dead band: every coin inside the band pays the same 0.01%, whatever its gap to spot | 2020-2022 | The hidden gap seems to push the price (price part positive in 11 of 12 versions, zero in one) | At best 0.2 net |
| Trapped crowd: crowded positions push the price only when the crowd is losing | 2020-2022 | The price part of carry is 1.1 to 1.3 where the crowd loses and -0.3 to -1.2 where it wins | At best 1.6 net, most of it from late 2020 |
| Pressure behind a wall: stocks locked at the daily price limit in Taiwan, Korea and China hide part of their shock; does it reach network neighbours? | 1995-2012 | No. Free stocks with locked neighbours move against them in Korea and China, not in Taiwan | Korea 0.5 net on few days, the others below 0 |
| Nine currencies, learner | 1986-2012 | At most 0.4 net | Closed |
| US Treasuries, learner, in excess of the short rate | 1982-2012 | 0.7 to 0.8 net, about the same as holding them (0.4 to 0.7) | Closed |
| Short sellers as a bundle of fibres: when one short goes wrong, the load moves to the others (European register of short positions by holder) | 2013-2017 | The mechanism exists: other shorts up 10%, this one is cut by about 1% of its size in 20 days (t -2.6) | No price effect (t below 1.1) |

Two mistakes were caught on the way and are worth remembering. Empty time blocks counted as data gave t-values of 6 and more for extreme funding; counted properly nothing steady was left. And a market average that includes the locked stocks made their neighbours look weak; against free stocks only, the effect in Taiwan was gone and the other two were smaller.

Not read in this search: coin prices after 2022, the short register after 2017 (only its row counts), and Asian prices, currencies and Treasuries after 2012. About 330 variants were looked at, which brings the count to about 2,400.
