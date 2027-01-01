# Ring or fade on the Treasury curve: an elastic string of bonds. Rules fixed before any return was computed (2026-12-31)

## Idea
The proposal's question needs peers that are really joined by springs. Two Treasuries with almost the same cash flows are: they must converge by maturity.
The curve is a string of coupled oscillators. Each bond's equilibrium is where its neighbours on the string hold it.
- Network: H, for each bond a local-linear fit through its neighbours in duration and coupon (Gaussian kernel, width 0.25 + 0.15 x duration years, itself excluded).
  L = I - H is the network operator. Displacement u = L y, the bond's yield minus the yield its neighbours imply. The same H is the hedge:
  every package (bond minus its neighbours) is neutral to level, slope and coupon by construction.
- Equation, per week: change of u = - k u - k' (u - its own usual u) + a (last week's change of u).
  a > 0 rings, a < 0 or 0 fades. k: spring to the neighbours. k': spring to the bond's trailing 252-day mean (at least 60 days).
- Dry friction (Onsager): positions z solve min z'Sz/2 - f'z + sum c|z - z_prev| / T, S diagonal (weekly variance of the package, trailing 252 days, floored at the
  cross-section's 20th percentile), c = package cost from quoted spreads, T = 1 / (1 - persistence of the forecast). No tuned parameter.

## Data and trading
- CRSP daily Treasuries, non-callable notes and bonds (itype 1, 2), 1 to 30 years left, at least 90 days since issue (avoids on-the-run specials).
- Signal: last trading day of the week. Trade: next day's close at the quoted bid or ask (full half-spread). Hold one week.
- Funding at the T-bill rate; shorts pay 20 bps a year more (repo specialness). Stress: 2x spreads and 50 bps.
- Returns are per $1 of capital at an average of $10 gross positions (scale set on the design years). Sharpe does not depend on it.

## Runs on the design years, 1998-2012 (3)
- SORT: textbook rich-cheap trade, no physics: equal duration risk, cheapest fifth minus richest fifth by u, rebalanced every 4 weeks, same hedge and costs.
- RAW: one spring (k) with friction. FULL: all three forces with friction. Coefficients: pooled OLS on 1998-2012, then frozen.
- Stop bar: drop without a test run unless FULL has net Sharpe >= 1.0, alpha t >= 2, stress net return > 0, alpha over SORT + factors t >= 2.

## One run on 2013-2024, pass bar, all required
1. Net Sharpe >= 1.0. 2. Net alpha t >= 2 on FF5 + Mom + ST_Rev + average Treasury return (Newey-West 6).
3. Net return > 0 in 2013-2018, in 2019-2024 and in the stress case. 4. Physics: alpha over SORT + factors t >= 2.
2025 stays unpulled as a last check. Data after 2012 is not pulled before the stop bar is met.

## Honesty
Seventh candidate of this session, first on bonds. Trading curve errors is a known hedge-fund trade (Duarte, Longstaff, Yu 2007; Hu, Pan, Wang 2013 use curve
errors as a liquidity gauge). New here, as far as I know: bond-level network of springs, its fitted equation of motion, and friction dynamics.
CRSP quotes are indicative; real trades in old issues may cost more. The stress case is there for that.

## Outcome: DROPPED at the design screen, no 2013-2024 run
FULL net Sharpe -0.11 (gross 1.01), SORT -1.65 (gross 2.37). Springs are significant (t 5.8 and 4.2), trading costs exceed the convergence. No data after 2012 was pulled.

# Candidate 10: kicking the string. Treasury auctions as impulses (written before any return around auctions was computed, 2026-12-31)
Auctions push yields up before the sale and let them relax after it (Lou, Yan, Zhang 2013, own-maturity windows). Here the curve is a damped string driven by
a known schedule of impulses. An auction at maturity m_a on day A displaces the yield at maturity m by G = exp(-|ln m - ln m_a| / l) exp(-|t - A| / tau):
it spreads to neighbours along the string and fades, no ringing. All auctions superpose. The expected velocity of the yield is the time derivative of the sum.
- Position (duration units) in maturity m, held from close t: sum over auctions of G x sign(t + 1/2 - A). Short before, long after. Cut at |t - A| > 15.
- tau in {3, 5, 8} trading days, l in {0.35, 0.7, 1.4}: the pair with the highest pooled t on 1998-2012, day-clustered. Then frozen. One amplitude, both sides.
- Traded bonds: the first off-the-run issue (second newest) of each original term 2, 3, 5, 7, 10, 30 years, if a new issue came within two years.
- Auction day A = trading day before a new issue's first CRSP quote (checked against known 2005 and 2010 auctions). Reopenings are not in CRSP: from 2009 the monthly
  10- and 30-year sales are placed 1 and 2 trading days after that month's 3-year auction, the regular Treasury pattern. The schedule is public in advance.
- Size: book scaled daily by 1 / trailing 60-day volatility of the average bond's return per unit of duration. Costs, funding, stress as in the first part (full half-spread, 20 bps
  on shorts; stress 2x and 50 bps). Trades at the close; positions depend only on the calendar and yesterday's volatility. Scale: 10% volatility on the design years.
- WINDOW (no string, no decay): own maturity only, short 5 days before, long 5 days after. FULL: the string.
- Stop bar: FULL net Sharpe >= 1.0, alpha t >= 2 (FF5 + Mom + ST_Rev + average Treasury return, monthly), stress > 0, and physics as in the first PREREG of this project:
  alpha over WINDOW + factors t >= 2, or net Sharpe above the 95th percentile of 40 books whose auctions sit at shuffled maturities.
- One run on 2013-2024 with the same bar plus both halves > 0.

## Outcome of candidate 10: DROPPED at the design screen, no 2013-2024 run
FULL net Sharpe 0.46 (gross 1.50), alpha t 1.80, stress negative. The kick and its decay are real (pooled t 5.7) but daily repositioning costs too much.
